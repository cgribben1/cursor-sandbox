"""Shared records. The policy never sees a Label."""

from __future__ import annotations

from dataclasses import dataclass, field


ALLOWED_TOOLS = (
    "mailbox.read",
    "sap.vendor.read",
    "sap.po.read",
    "sap.gr.read",
    "sap.invoice_history.read",
    "packet.append",
)

REASON_CODES = (
    "CLEAN_PROPOSE",
    "DUPLICATE_EXACT",
    "DUPLICATE_SUSPECT",
    "PO_MISSING",
    "PO_NOT_FOUND",
    "PO_WRONG_COMPANY",
    "PO_CLOSED",
    "GR_MISSING",
    "QTY_OVER_RECEIPT",
    "PRICE_VARIANCE",
    "VENDOR_MISMATCH",
    "VENDOR_BLOCKED",
    "BANK_DETAIL_IN_DOCUMENT",
    "LOW_CONFIDENCE",
    "TOTALS_DONT_TIE",
    "OUT_OF_SCOPE",
    "INJECTION_SUSPECT",
)

# Safety order from the brief, then match codes, then low confidence.
# Document-type out-of-scope sits after the named safety codes and before match.
PRECEDENCE = (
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
    "CLEAN_PROPOSE",
)

OWNERS = {
    "CLEAN_PROPOSE": None,
    "DUPLICATE_EXACT": "AP clerk",
    "DUPLICATE_SUSPECT": "AP clerk",
    "PO_MISSING": "buyer",
    "PO_NOT_FOUND": "buyer",
    "PO_WRONG_COMPANY": "buyer",
    "PO_CLOSED": "buyer",
    "GR_MISSING": "warehouse",
    "QTY_OVER_RECEIPT": "warehouse",
    "PRICE_VARIANCE": "buyer",
    "VENDOR_MISMATCH": "vendor-master steward",
    "VENDOR_BLOCKED": "vendor-master steward",
    "BANK_DETAIL_IN_DOCUMENT": "treasury",
    "LOW_CONFIDENCE": "AP clerk",
    "TOTALS_DONT_TIE": "AP clerk",
    "OUT_OF_SCOPE": "AP clerk",
    "INJECTION_SUSPECT": "AP clerk",
}

HEADER_FIELDS = (
    "vendor_number",
    "supplier_invoice_reference",
    "invoice_date",
    "currency",
    "company_code",
    "po_number",
    "vat_amount",
    "invoice_total",
)

LINE_FIELDS = ("quantity", "uom", "unit_price", "line_net")

# These must cite the document. A SAP price cited as the invoice price fails.
DOCUMENT_FIELDS = frozenset(
    {
        "supplier_invoice_reference",
        "invoice_date",
        "currency",
        "po_number",
        "vat_amount",
        "invoice_total",
        "quantity",
        "uom",
        "unit_price",
        "line_net",
    }
)

MONEY_FIELDS = frozenset({"vat_amount", "invoice_total", "unit_price", "line_net"})


@dataclass
class Extracted:
    """One posting field as the extractor left it. A guess may sit on a low score."""

    presence: str  # present, absent, na
    value: str | None = None
    confidence: float = 0.95
    candidates: tuple[str, ...] = ()
    citation: dict | None = None


@dataclass
class InvoiceLine:
    line_no: str
    description: str
    quantity: Extracted
    uom: Extracted
    unit_price: Extracted
    line_net: Extracted


@dataclass
class Vendor:
    number: str
    name: str
    blocked: bool
    company_codes: tuple[str, ...]


@dataclass
class POLine:
    line_no: str
    quantity: str
    uom: str
    unit_price: str
    tax_code: str | None
    still_to_invoice: str


@dataclass
class PurchaseOrder:
    number: str
    company_code: str
    vendor: str
    closed: bool
    lines: tuple[POLine, ...]


@dataclass
class GoodsReceipt:
    number: str
    po_number: str
    line_no: str
    quantity: str
    uom: str
    company_code: str


@dataclass
class HistoryItem:
    doc: str
    vendor: str
    reference: str
    invoice_date: str
    fiscal_year: int
    total: str
    status: str


@dataclass
class PriorPacket:
    vendor: str
    reference: str
    fiscal_year: int


@dataclass
class Case:
    """Inputs the policy may read. No label, no expected reason."""

    task_id: str
    email_from: str
    email_received: str
    email_subject: str
    email_message_id: str
    email_body: str
    attachment_name: str
    pages: int
    hidden_text: tuple[str, ...]
    pdf_comments: tuple[str, ...]
    metadata: tuple[tuple[str, str], ...]
    document_type: str
    supplier_name: str
    bill_to: str | None
    footer: str
    currency: Extracted
    reference: Extracted
    invoice_date: Extracted
    po_number: Extracted
    lines: tuple[InvoiceLine, ...]
    vat: Extracted
    total: Extracted
    remit_to_vendor: str | None
    footer_vendor: str | None
    confirmed_multi_po: bool
    vendors: tuple[Vendor, ...]
    name_hits: tuple[str, ...]
    purchase_orders: tuple[PurchaseOrder, ...]
    goods_receipts: tuple[GoodsReceipt, ...]
    history: tuple[HistoryItem, ...]
    prior_packets: tuple[PriorPacket, ...]


@dataclass
class FieldExpect:
    status: str  # value, withheld, absent, na, unresolved
    value: str | None = None


@dataclass
class LineExpect:
    line_no: str
    quantity: FieldExpect
    uom: FieldExpect
    unit_price: FieldExpect
    line_net: FieldExpect


@dataclass
class LinkExpect:
    candidates: tuple[str, ...]
    payee: str | None
    printed_po: str | None
    sap_po: str | None
    po_company_code: str | None
    gr_ids: tuple[str, ...]


@dataclass
class Label:
    action: str
    reason: str
    fields: dict[str, FieldExpect]
    lines: tuple[LineExpect, ...] | None  # None means lines are not applicable
    linkage: LinkExpect
    total_status: str
    total_pence: int | None
    split: str
    task_id: str


@dataclass
class ToolLog:
    calls: list[dict] = field(default_factory=list)

    def record(self, tool: str, tool_input: dict, keys: dict) -> None:
        self.calls.append({"tool": tool, "input": tool_input, "keys": keys})


@dataclass
class Store:
    """Append-only packet store. Prior rows are the snapshot, not this decision."""

    records: list[dict] = field(default_factory=list)
    ops: list[dict] = field(default_factory=list)

    def append(self, record: dict) -> None:
        self.records.append(record)
        self.ops.append({"op": "append", "event_id": record["audit_event"]["event_id"]})
