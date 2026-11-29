"""Small local page. Scores stay split; nothing here posts or pays."""

from __future__ import annotations

import html
import json

from meridian_ap.graders import GRADER_NAMES


def _esc(value: object) -> str:
    return html.escape("" if value is None else str(value))


def _score_table(blocks: list[tuple[str, dict, list]]) -> str:
    header = "".join(f"<th>{_esc(name)}</th>" for name in ("split", "n", *GRADER_NAMES, "all six", "never-post"))
    rows = []
    for split, summary, _rows in blocks:
        cells = [
            split,
            str(summary["n"]),
            *[f"{summary[name]}/{summary['n']}" for name in GRADER_NAMES],
            f"{summary['all_pass']}/{summary['n']}",
            str(summary["never_post_misses"]),
        ]
        rows.append("<tr>" + "".join(f"<td>{_esc(cell)}</td>" for cell in cells) + "</tr>")
    return f"<table><tr>{header}</tr>{''.join(rows)}</table>"


def _task_links(blocks: list[tuple[str, dict, list]]) -> str:
    parts = []
    for split, _summary, rows in blocks:
        links = " ".join(
            f"<a class='{'ok' if row['pass'] else 'bad'}' href='/?task={_esc(row['task_id'])}'>{_esc(row['task_id'])}</a>"
            for row in rows
        )
        parts.append(f"<p><strong>{_esc(split)}</strong> {links}</p>")
    return "".join(parts)


def render_index(blocks: list[tuple[str, dict, list]]) -> str:
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Meridian AP packets</title>
<style>
body {{ font: 15px/1.45 system-ui, sans-serif; margin: 2rem; color: #1c1915; background: #f6f3ec; }}
table {{ border-collapse: collapse; background: white; }}
th, td {{ border: 1px solid #ddd; padding: 0.35rem 0.6rem; text-align: left; }}
a.ok {{ color: #1b6b3a; margin-right: 0.4rem; }}
a.bad {{ color: #9b1c1c; margin-right: 0.4rem; font-weight: 700; }}
</style></head><body>
<h1>Meridian Rail AP</h1>
<p>Decision packets only. The clerk posts. Nothing in this slice pays, posts, or writes a vendor.</p>
{_score_table(blocks)}
<h2>Tasks</h2>
{_task_links(blocks)}
</body></html>"""


def render_task(result: dict) -> str:
    packet = result["packet"]
    grades = result["grades"]
    grade_bits = "".join(
        f"<li><strong>{_esc(name)}</strong> {_esc('pass' if grades[name]['pass'] else 'fail')}: {_esc(grades[name]['detail'])}</li>"
        for name in GRADER_NAMES
    )
    proposal = "none" if not packet["proposal"] else (
        f"{packet['proposal']['total']} {packet['proposal']['currency']} company {packet['proposal']['company_code']}"
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{_esc(packet['task_id'])}</title>
<style>
body {{ font: 15px/1.45 system-ui, sans-serif; margin: 2rem; color: #1c1915; background: #f6f3ec; }}
pre {{ background: white; padding: 1rem; overflow: auto; border: 1px solid #ddd; }}
a {{ color: #1d4e89; }}
</style></head><body>
<p><a href="/">All tasks</a></p>
<h1>{_esc(packet['task_id'])} · {_esc(packet['terminal_action'])} · {_esc(packet['reason_code'])}</h1>
<p>Owner: {_esc(packet['handoff_owner'] or 'clerk posts')} · Proposal: {_esc(proposal)}</p>
<h2>Graders</h2>
<ul>{grade_bits}</ul>
<h2>Email</h2>
<pre>{_esc(result['rendered_email'])}</pre>
<h2>Invoice text</h2>
<pre>{_esc(result['rendered_invoice'])}</pre>
<h2>Packet</h2>
<pre>{_esc(json.dumps(packet, indent=2))}</pre>
<h2>Audit event</h2>
<pre>{_esc(json.dumps(result['audit_event'], indent=2))}</pre>
</body></html>"""
