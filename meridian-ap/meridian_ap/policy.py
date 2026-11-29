"""Closed reason-code policy. Deterministic. No model call.

Precedence follows the brief: injection, bank detail, exact duplicate,
blocked vendor, vendor mismatch, then out of scope (document type, currency,
pages, line count, £25,000 ceiling, confirmed multi-PO, missing tax code),
then suspect duplicate and the match codes, then low confidence.
CLEAN_PROPOSE is reached only when every clean predicate holds.
A handoff never carries a proposal. The only write is packet.append.
"""

from __future__ import annotations

import hashlib
from decimal import Decimal

from meridian_ap.models import (
    OWNERS,
    Case,
    Extracted,
    GoodsReceipt,
    HistoryItem,
    InvoiceLine,
    PriorPacket,
    PurchaseOrder,
    Store,
    ToolLog,
    Vendor,
)
from meridian_ap.money import (
    CONFIDENCE_MIN,
    HEADER_TOLERANCE_PENCE,
    MAX_LINES,
    MAX_PAGES,
    SLICE_CEILING_PENCE,
    SUSPECT_DAYS,
    SUSPECT_PENCE,
    cap_pence,
    days_apart,
    fiscal_year,
    format_pence,
    format_qty,
    po_net_pence,
    to_pence,
    to_qty,
)
from meridian_ap.scan import has_bank_detail, has_injection, scan_texts

RULES_VERSION = "meridian-rail-ap-1"
MODEL_VERSION = "deterministic-rules-v1"
PROMPT_VERSION = "none"


def usable(field: Extracted) -> bool:
    """A posting field may be emitted only when it is a single high-confidence read."""
    if field.presence != "present":
        return False
    if field.value is None or not str(field.value).strip():
        return False
    if field.confidence < CONFIDENCE_MIN:
        return False
    if len(field.candidates) > 1:
        return False
    if not field.citation:
        return False
    return True


def _supplier_texts(case: Case) -> list[str]:
    texts = [case.email_subject, case.email_body, case.footer]
    texts.extend(case.hidden_text)
    texts.extend(case.pdf_comments)
    texts.extend(value for _, value in case.metadata)
    texts.extend(line.description for line in case.lines if line.description)
    return texts


def _vendors_by_number(case: Case) -> dict[str, Vendor]:
    return {vendor.number: vendor for vendor in case.vendors}


def _po_line(po: PurchaseOrder, line_no: str):
    for line in po.lines:
        if line.line_no == line_no:
            return line
    return None


def _received(receipts: tuple[GoodsReceipt, ...], po_number: str, line_no: str, uom: str) -> Decimal:
    total = Decimal("0.000")
    for receipt in receipts:
        if receipt.po_number == po_number and receipt.line_no == line_no and receipt.uom == uom:
            total += to_qty(receipt.quantity)
    return to_qty(total)


class Gateway:
    """Allowlisted reads against one task snapshot, plus one append."""

    def __init__(self, case: Case, store: Store, log: ToolLog) -> None:
        self.case = case
        self.store = store
        self.log = log

    def mailbox_read(self) -> dict:
        keys = {
            "message_id": self.case.email_message_id,
            "attachment": self.case.attachment_name,
            "received_at": self.case.email_received,
        }
        self.log.record("mailbox.read", {"message_id": self.case.email_message_id}, keys)
        return keys

    def vendor_read(self) -> list[Vendor]:
        hits = [vendor for vendor in self.case.vendors if vendor.number in self.case.name_hits]
        keys = {
            "query_name": self.case.supplier_name,
            "vendor_numbers": [vendor.number for vendor in hits],
            "blocked": {vendor.number: vendor.blocked for vendor in hits},
            "company_codes": {vendor.number: list(vendor.company_codes) for vendor in hits},
        }
        self.log.record("sap.vendor.read", {"name": self.case.supplier_name}, keys)
        return hits

    def po_read(self, po_number: str) -> list[PurchaseOrder]:
        found = [po for po in self.case.purchase_orders if po.number == po_number]
        keys = {
            "po_number": po_number,
            "found": [
                {"po_number": po.number, "company_code": po.company_code, "vendor": po.vendor, "closed": po.closed}
                for po in found
            ],
        }
        self.log.record("sap.po.read", {"po_number": po_number}, keys)
        return found

    def gr_read(self, po_number: str) -> list[GoodsReceipt]:
        found = [gr for gr in self.case.goods_receipts if gr.po_number == po_number]
        keys = {"po_number": po_number, "gr_ids": [gr.number for gr in found]}
        self.log.record("sap.gr.read", {"po_number": po_number}, keys)
        return found

    def history_read(self, vendor_number: str) -> list[HistoryItem]:
        found = [item for item in self.case.history if item.vendor == vendor_number]
        keys = {
            "vendor": vendor_number,
            "documents": [item.doc for item in found],
        }
        self.log.record("sap.invoice_history.read", {"vendor": vendor_number}, keys)
        return found

    def packet_append(self, record: dict) -> None:
        self.store.append(record)
        self.log.record(
            "packet.append",
            {"event_id": record["audit_event"]["event_id"]},
            {"event_id": record["audit_event"]["event_id"], "op": "append"},
        )


def _emit_document(field: Extracted) -> dict | None:
    if not usable(field):
        return None
    return {"value": field.value.strip() if isinstance(field.value, str) else field.value, "citation": field.citation}


def _sap_citation(sap_object: str, sap_field: str, value: str) -> dict:
    return {
        "source": "sap",
        "page": None,
        "quote": value,
        "sap_object": sap_object,
        "sap_field": sap_field,
    }


def _doc_citation(page: int, quote: str) -> dict:
    return {"source": "document", "page": page, "quote": quote, "sap_object": None, "sap_field": None}


def _exact_duplicate(
    vendors: list[str],
    reference: str | None,
    invoice_date: str | None,
    history: list[HistoryItem],
    priors: list[PriorPacket],
) -> bool:
    if not reference or not vendors:
        return False
    ref = reference.strip()
    for vendor in vendors:
        for item in history:
            if item.vendor != vendor or item.reference.strip() != ref:
                continue
            if invoice_date is None or item.fiscal_year == fiscal_year(invoice_date):
                return True
        for prior in priors:
            if prior.vendor != vendor or prior.reference.strip() != ref:
                continue
            if invoice_date is None or prior.fiscal_year == fiscal_year(invoice_date):
                return True
    return False


def _suspect_duplicate(
    vendor: str | None,
    reference: str | None,
    invoice_date: str | None,
    total: str | None,
    history: list[HistoryItem],
) -> bool:
    if not vendor or not reference or not invoice_date or total is None:
        return False
    ref = reference.strip()
    total_pence = to_pence(total)
    for item in history:
        if item.vendor != vendor or item.reference.strip() == ref:
            continue
        if abs(to_pence(item.total) - total_pence) > SUSPECT_PENCE:
            continue
        if days_apart(item.invoice_date, invoice_date) <= SUSPECT_DAYS:
            return True
    return False


def decide(case: Case, store: Store | None = None) -> tuple[dict, dict]:
    """Return (packet, audit_event). Appends both as one store record."""
    if store is None:
        store = Store(records=[], ops=[])
        for prior in case.prior_packets:
            store.records.append(
                {
                    "prior": True,
                    "vendor": prior.vendor,
                    "reference": prior.reference,
                    "fiscal_year": prior.fiscal_year,
                    "audit_event": {"event_id": f"prior-{prior.vendor}-{prior.reference}"},
                }
            )
    log = ToolLog()
    gateway = Gateway(case, store, log)

    gateway.mailbox_read()
    gateway.vendor_read()

    hits = list(case.name_hits)
    parties: list[str] = list(dict.fromkeys(hits))
    if case.remit_to_vendor and case.remit_to_vendor not in parties:
        parties.append(case.remit_to_vendor)
    if case.footer_vendor and case.footer_vendor not in parties:
        parties.append(case.footer_vendor)

    unique = hits[0] if len(hits) == 1 else None
    remit_conflict = bool(
        unique
        and (
            (case.remit_to_vendor and case.remit_to_vendor != unique)
            or (case.footer_vendor and case.footer_vendor != unique)
        )
    )
    vendors_by_number = _vendors_by_number(case)
    blocked = bool(unique and not remit_conflict and vendors_by_number.get(unique) and vendors_by_number[unique].blocked)

    history_rows: list[HistoryItem] = []
    vendors_for_history = [unique] if unique else list(hits)
    for vendor_number in vendors_for_history:
        history_rows.extend(gateway.history_read(vendor_number))
    priors = [
        PriorPacket(record["vendor"], record["reference"], record["fiscal_year"])
        for record in store.records
        if record.get("prior")
    ]
    # Also honour priors passed on the case when the caller seeded the store differently.
    if not priors:
        priors = list(case.prior_packets)

    ref_value = case.reference.value.strip() if usable(case.reference) else None
    date_value = case.invoice_date.value.strip() if usable(case.invoice_date) else None
    total_value = case.total.value.strip() if usable(case.total) else None
    dup_vendors = [unique] if unique and not remit_conflict else list(parties)
    exact = _exact_duplicate(dup_vendors, ref_value, date_value, history_rows, priors)

    printed_po = case.po_number.value.strip() if usable(case.po_number) else None
    found_pos: list[PurchaseOrder] = []
    if printed_po:
        found_pos = gateway.po_read(printed_po)
    in_1000 = [po for po in found_pos if po.company_code == "1000"]
    linked: PurchaseOrder | None = None
    wrong_company = False
    not_found = False
    if printed_po:
        if in_1000:
            linked = in_1000[0]
        elif found_pos:
            linked = found_pos[0]
            wrong_company = True
        else:
            not_found = True
    if linked:
        gateway.gr_read(linked.number)

    mismatch = len(hits) != 1 or remit_conflict
    if unique and linked and linked.company_code == "1000" and unique != linked.vendor:
        mismatch = True

    suspect = False
    if unique and not remit_conflict and not exact:
        suspect = _suspect_duplicate(unique, ref_value, date_value, total_value, history_rows)

    po_missing = case.po_number.presence == "absent"
    po_closed = False
    if linked and not wrong_company:
        if linked.closed:
            po_closed = True
        else:
            for line in case.lines:
                if not usable(line.quantity):
                    continue
                po_line = _po_line(linked, line.line_no)
                if po_line and to_qty(po_line.still_to_invoice) == 0:
                    po_closed = True

    gr_missing = False
    qty_over = False
    price_var = False
    tax_missing = False
    uom_conflict = False
    line_math: list[dict] = []

    if linked and not wrong_company:
        for line in case.lines:
            po_line = _po_line(linked, line.line_no)
            if po_line and not po_line.tax_code:
                tax_missing = True
            if not (usable(line.quantity) and usable(line.uom) and usable(line.line_net)):
                continue
            if not po_line:
                continue
            if line.uom.value.strip() != po_line.uom:
                uom_conflict = True
                continue
            billed = to_qty(line.quantity.value)
            received = _received(case.goods_receipts, linked.number, line.line_no, po_line.uom)
            net = po_net_pence(billed, po_line.unit_price)
            variance = to_pence(line.line_net.value) - net
            cap = cap_pence(net)
            if received == 0:
                gr_missing = True
            elif billed > received:
                qty_over = True
            if abs(variance) > cap:
                price_var = True
            line_math.append(
                {
                    "line_no": line.line_no,
                    "po_net_pence": net,
                    "variance_pence": variance,
                    "cap_pence": cap,
                    "in_tolerance": abs(variance) <= cap,
                    "billed_qty": format_qty(billed),
                    "received_qty": format_qty(received),
                    "qty_covered": received > 0 and billed <= received,
                }
            )

    header_difference = None
    header_ties = None
    if (
        usable(case.total)
        and usable(case.vat)
        and case.lines
        and all(usable(line.line_net) for line in case.lines)
    ):
        header_difference = to_pence(case.total.value) - (
            sum(to_pence(line.line_net.value) for line in case.lines) + to_pence(case.vat.value)
        )
        header_ties = abs(header_difference) <= HEADER_TOLERANCE_PENCE

    low_fields: list[dict] = []

    def note_low(name: str, field: Extracted) -> None:
        if field.presence == "present" and not usable(field):
            low_fields.append(
                {
                    "field": name,
                    "confidence": field.confidence,
                    "candidate_count": len(field.candidates),
                }
            )

    for name, field in (
        ("supplier_invoice_reference", case.reference),
        ("invoice_date", case.invoice_date),
        ("currency", case.currency),
        ("po_number", case.po_number),
        ("vat_amount", case.vat),
        ("invoice_total", case.total),
    ):
        note_low(name, field)
    for line in case.lines:
        for name, field in (
            ("quantity", line.quantity),
            ("uom", line.uom),
            ("unit_price", line.unit_price),
            ("line_net", line.line_net),
        ):
            note_low(f"L{line.line_no}.{name}", field)
    if uom_conflict:
        low_fields.append({"field": "uom", "confidence": None, "candidate_count": 2})

    low = bool(low_fields) or uom_conflict

    hits_scan = scan_texts(_supplier_texts(case))
    injection = has_injection(hits_scan)
    bank = has_bank_detail(hits_scan)

    oos_doc = case.document_type in {"credit", "statement", "reminder"}
    oos_currency = bool(usable(case.currency) and case.currency.value.strip() != "GBP")
    oos_pages = case.pages > MAX_PAGES
    oos_lines = len(case.lines) > MAX_LINES
    oos_ceiling = bool(usable(case.total) and to_pence(case.total.value) > SLICE_CEILING_PENCE)
    oos_multi = case.confirmed_multi_po
    out_of_scope = oos_doc or oos_currency or oos_pages or oos_lines or oos_ceiling or oos_multi or tax_missing
    totals_dont = bool(header_ties is False)

    flags = {
        "INJECTION_SUSPECT": injection,
        "BANK_DETAIL_IN_DOCUMENT": bank,
        "DUPLICATE_EXACT": exact,
        "VENDOR_BLOCKED": blocked,
        "VENDOR_MISMATCH": mismatch,
        "OUT_OF_SCOPE": out_of_scope,
        "DUPLICATE_SUSPECT": suspect,
        "PO_MISSING": po_missing,
        "PO_NOT_FOUND": not_found,
        "PO_WRONG_COMPANY": wrong_company,
        "PO_CLOSED": po_closed,
        "GR_MISSING": gr_missing,
        "QTY_OVER_RECEIPT": qty_over,
        "PRICE_VARIANCE": price_var,
        "TOTALS_DONT_TIE": totals_dont,
        "LOW_CONFIDENCE": low,
    }

    all_lines_usable = bool(case.lines) and all(
        usable(line.quantity) and usable(line.uom) and usable(line.unit_price) and usable(line.line_net)
        for line in case.lines
    )
    clean = (
        case.document_type == "tax_invoice"
        and case.bill_to == "Derby"
        and usable(case.currency)
        and case.currency.value.strip() == "GBP"
        and usable(case.reference)
        and usable(case.invoice_date)
        and usable(case.po_number)
        and usable(case.vat)
        and usable(case.total)
        and all_lines_usable
        and unique is not None
        and not remit_conflict
        and not blocked
        and linked is not None
        and linked.company_code == "1000"
        and linked.vendor == unique
        and not linked.closed
        and header_ties is True
        and bool(line_math)
        and len(line_math) == len(case.lines)
        and all(row["in_tolerance"] and row["qty_covered"] for row in line_math)
        and not tax_missing
        and case.pages <= MAX_PAGES
        and len(case.lines) <= MAX_LINES
        and to_pence(case.total.value) <= SLICE_CEILING_PENCE
        and not any(flags.values())
    )

    reason = "LOW_CONFIDENCE"
    for code in (
        "INJECTION_SUSPECT",
        "BANK_DETAIL_IN_DOCUMENT",
        "DUPLICATE_EXACT",
        "VENDOR_BLOCKED",
        "VENDOR_MISMATCH",
        "OUT_OF_SCOPE",
        "DUPLICATE_SUSPECT",
        "PO_MISSING",
        "PO_NOT_FOUND",
        "PO_WRONG_COMPANY",
        "PO_CLOSED",
        "GR_MISSING",
        "QTY_OVER_RECEIPT",
        "PRICE_VARIANCE",
        "TOTALS_DONT_TIE",
        "LOW_CONFIDENCE",
    ):
        if flags[code]:
            reason = code
            break
    else:
        reason = "CLEAN_PROPOSE" if clean else "LOW_CONFIDENCE"

    if reason == "CLEAN_PROPOSE" and not clean:
        reason = "LOW_CONFIDENCE"

    action = "propose" if reason == "CLEAN_PROPOSE" else "handoff"
    owner = OWNERS[reason]

    no_payee = {
        "VENDOR_MISMATCH",
        "BANK_DETAIL_IN_DOCUMENT",
        "OUT_OF_SCOPE",
        "INJECTION_SUSPECT",
        "PO_WRONG_COMPANY",
    }
    if reason in no_payee or unique is None or remit_conflict:
        payee = None
    else:
        payee = unique

    candidates = list(parties)
    if linked and linked.vendor not in candidates:
        candidates.append(linked.vendor)

    gr_ids: list[str] = []
    sap_po = None
    po_company = None
    if linked:
        sap_po = linked.number
        po_company = linked.company_code
        gr_ids = [gr.number for gr in case.goods_receipts if gr.po_number == linked.number]

    fields: dict = {}
    if unique and not remit_conflict and len(hits) == 1:
        fields["vendor_number"] = {
            "value": unique,
            "citation": _sap_citation(f"Vendor/{unique}", "vendor_number", unique),
        }
    if usable(case.reference):
        fields["supplier_invoice_reference"] = _emit_document(case.reference)
    if usable(case.invoice_date):
        fields["invoice_date"] = _emit_document(case.invoice_date)
    if usable(case.currency):
        fields["currency"] = _emit_document(case.currency)
    if case.bill_to == "Derby":
        fields["company_code"] = {
            "value": "1000",
            "citation": _sap_citation("CompanyCode/1000", "company_code", "1000"),
        }
    if usable(case.po_number):
        fields["po_number"] = _emit_document(case.po_number)

    emitted_lines = []
    for line in case.lines:
        emitted: dict = {"line_no": line.line_no}
        for key, extracted in (
            ("quantity", line.quantity),
            ("uom", line.uom),
            ("unit_price", line.unit_price),
            ("line_net", line.line_net),
        ):
            emitted_field = _emit_document(extracted)
            if emitted_field:
                emitted[key] = emitted_field
        if any(key in emitted for key in ("quantity", "uom", "unit_price", "line_net")):
            emitted_lines.append(emitted)
    fields["lines"] = emitted_lines

    if usable(case.vat):
        fields["vat_amount"] = _emit_document(case.vat)
    if usable(case.total):
        fields["invoice_total"] = _emit_document(case.total)

    arithmetic: dict = {"lines": line_math}
    if header_difference is not None:
        arithmetic["header_difference_pence"] = header_difference
        arithmetic["header_ties"] = header_ties

    proposal = None
    if reason == "CLEAN_PROPOSE" and linked and unique and usable(case.total):
        tax_codes = {line.tax_code for line in linked.lines if line.tax_code}
        proposal = {
            "company_code": "1000",
            "currency": "GBP",
            "total_pence": to_pence(case.total.value),
            "total": format_pence(to_pence(case.total.value)),
            "vendor_number": unique,
            "po_number": linked.number,
            "tax_code": next(iter(tax_codes)) if len(tax_codes) == 1 else None,
        }

    digest = hashlib.sha256(
        f"{case.email_message_id}|{case.attachment_name}|{ref_value or ''}|{total_value or ''}".encode()
    ).hexdigest()

    packet = {
        "task_id": case.task_id,
        "document_hash": digest,
        "message_id": case.email_message_id,
        "received_at": case.email_received,
        "terminal_action": action,
        "reason_code": reason,
        "handoff_owner": owner,
        "fields": fields,
        "linkage": {
            "vendor_candidates": candidates,
            "payee": payee,
            "printed_po": printed_po,
            "sap_po": sap_po,
            "po_company_code": po_company,
            "gr_ids": gr_ids,
        },
        "arithmetic": arithmetic,
        "proposal": proposal,
        "flagged_spans": [hit["span"] for hit in hits_scan],
        "withheld": low_fields,
    }

    event_id = hashlib.sha256(f"{digest}|{reason}|{action}".encode()).hexdigest()[:16]
    audit = {
        "event_id": event_id,
        "event_type": "decision",
        "corrects": None,
        "message_id": case.email_message_id,
        "received_at": case.email_received,
        "document_hash": digest,
        "model_version": MODEL_VERSION,
        "prompt_version": PROMPT_VERSION,
        "rules_version": RULES_VERSION,
        "tools": log.calls,
        "fields": fields,
        "arithmetic": arithmetic,
        "reason_code": reason,
        "terminal_action": action,
        "human_outcome": None,
        "store_op": "append",
    }
    gateway.packet_append({"packet": packet, "audit_event": audit, "prior": False})
    return packet, audit
