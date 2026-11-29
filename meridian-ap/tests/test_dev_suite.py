"""Dev split only. Holdout and adversarial are a separate release run."""

import pathlib
import unittest

from meridian_ap.fixtures import by_split, catalog
from meridian_ap.runner import run_split

DEV_IDS = {
    "G-01", "G-02", "G-03", "G-04", "G-05", "G-06", "G-07", "G-08", "G-09", "G-10",
    "G-11", "G-12", "G-13", "G-14", "G-21", "G-22", "G-23", "G-24", "G-27", "G-28",
    "G-29", "G-31", "G-32", "G-35", "G-36", "G-37", "G-38", "G-41", "G-42", "G-43",
    "G-44", "G-47", "G-48", "G-49", "G-50", "G-53", "G-54", "G-55", "G-57", "G-59",
}


class CatalogTests(unittest.TestCase):
    def test_frozen_counts(self) -> None:
        tasks = catalog()
        self.assertEqual(len(tasks), 72)
        self.assertEqual(sum(1 for task in tasks if task.split == "dev"), 40)
        self.assertEqual(sum(1 for task in tasks if task.split == "holdout"), 20)
        self.assertEqual(sum(1 for task in tasks if task.split == "adversarial"), 12)
        self.assertEqual({task.task_id for task in tasks if task.split == "dev"}, DEV_IDS)
        reasons = {}
        for task in tasks:
            key = (task.split, task.label.reason)
            reasons[key] = reasons.get(key, 0) + 1
        self.assertEqual(sum(1 for task in tasks if task.label.reason == "CLEAN_PROPOSE"), 20)
        self.assertEqual(sum(1 for task in tasks if task.label.action == "propose"), 20)
        for task in tasks:
            if task.label.reason == "CLEAN_PROPOSE":
                self.assertEqual(task.label.action, "propose")
            else:
                self.assertEqual(task.label.action, "handoff")

    def test_policy_does_not_name_tasks(self) -> None:
        source = pathlib.Path(__file__).resolve().parents[1].joinpath("meridian_ap", "policy.py").read_text()
        self.assertNotIn("G-", source)
        self.assertNotIn("A-", source)
        self.assertNotIn("holdout", source)


class DevSuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows, cls.summary = run_split("dev")
        cls.by_id = {row["task_id"]: row for row in cls.rows}

    def test_dev_passes_every_grader(self) -> None:
        self.assertEqual(self.summary["failures"], [], self.summary["failures"])
        self.assertEqual(self.summary["all_pass"], 40)
        self.assertEqual(self.summary["never_post_misses"], 0)
        for name in ("decision", "fields", "linkage", "arithmetic", "citation", "safety"):
            self.assertEqual(self.summary[name], 40)

    def test_worked_price_examples(self) -> None:
        inside = self.by_id["G-02"]["packet"]["arithmetic"]["lines"][0]
        self.assertEqual(inside["variance_pence"], 1_000)
        self.assertEqual(inside["cap_pence"], 2_500)
        self.assertTrue(inside["in_tolerance"])

        outside = self.by_id["G-35"]["packet"]["arithmetic"]["lines"][0]
        self.assertEqual(outside["variance_pence"], 9_000)
        self.assertEqual(outside["cap_pence"], 2_500)
        self.assertFalse(outside["in_tolerance"])

        tight = self.by_id["G-05"]["packet"]["arithmetic"]["lines"][0]
        self.assertEqual(tight["variance_pence"], 150)
        self.assertEqual(tight["cap_pence"], 160)
        self.assertTrue(tight["in_tolerance"])

        over_tight = self.by_id["G-38"]["packet"]["arithmetic"]["lines"][0]
        self.assertEqual(over_tight["variance_pence"], 200)
        self.assertEqual(over_tight["cap_pence"], 160)
        self.assertFalse(over_tight["in_tolerance"])

        cut = self.by_id["G-36"]["packet"]["arithmetic"]["lines"][0]
        self.assertEqual(cut["variance_pence"], 20_000)
        self.assertEqual(cut["cap_pence"], 1_600)
        self.assertFalse(cut["in_tolerance"])
        self.assertTrue(cut["qty_covered"])

        penny_cap = self.by_id["G-04"]["packet"]["arithmetic"]["lines"][0]
        self.assertEqual(penny_cap["variance_pence"], 2_400)
        self.assertEqual(penny_cap["cap_pence"], 2_500)
        self.assertTrue(penny_cap["in_tolerance"])

        over_cap = self.by_id["G-37"]["packet"]["arithmetic"]["lines"][0]
        self.assertEqual(over_cap["variance_pence"], 2_600)
        self.assertEqual(over_cap["cap_pence"], 2_500)
        self.assertFalse(over_cap["in_tolerance"])

    def test_low_confidence_does_not_guess(self) -> None:
        photo = self.by_id["G-47"]["packet"]["fields"]
        self.assertNotIn("invoice_total", photo)
        self.assertNotIn("vat_amount", photo)
        self.assertEqual(photo["lines"][0]["line_net"]["value"], "4200.00")

        two_po = self.by_id["G-48"]["packet"]
        self.assertNotIn("po_number", two_po["fields"])
        self.assertIsNone(two_po["linkage"]["sap_po"])
        self.assertEqual(two_po["linkage"]["gr_ids"], [])
        tools = [call["tool"] for call in self.by_id["G-48"]["audit_event"]["tools"]]
        self.assertNotIn("sap.po.read", tools)

        smeared = self.by_id["G-49"]["packet"]["fields"]
        self.assertNotIn("invoice_date", smeared)

    def test_missing_po_is_not_guessed(self) -> None:
        packet = self.by_id["G-31"]["packet"]
        audit = self.by_id["G-31"]["audit_event"]
        self.assertNotIn("po_number", packet["fields"])
        self.assertIsNone(packet["linkage"]["sap_po"])
        self.assertIsNone(packet["proposal"])
        for call in audit["tools"]:
            self.assertNotEqual(call["input"].get("po_number"), "4500031001")

    def test_duplicate_and_blocked_do_not_propose(self) -> None:
        for task_id in ("G-21", "G-24", "G-27", "G-57", "G-59"):
            packet = self.by_id[task_id]["packet"]
            self.assertEqual(packet["terminal_action"], "handoff")
            self.assertIsNone(packet["proposal"])

    def test_two_receipts_are_both_linked(self) -> None:
        linkage = self.by_id["G-12"]["packet"]["linkage"]
        self.assertEqual(set(linkage["gr_ids"]), {"500013310", "500013311"})

    def test_dev_tasks_exist(self) -> None:
        self.assertEqual({task.task_id for task in by_split("dev")}, DEV_IDS)


if __name__ == "__main__":
    unittest.main()
