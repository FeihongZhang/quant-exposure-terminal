"""
Import Bloomberg weekly valuation export (.xlsx with 'NDX num' and 'SOX num' sheets)
into a clean, version-controlled CSV (`data/bloomberg_valuation.csv`) with zero third-party
Excel dependencies (uses stdlib zipfile + xml.etree.ElementTree).

Usage:
    python import_bloomberg_valuation.py <path_to_bloomberg.xlsx>
"""

import csv
import os
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta

EXCEL_EPOCH = datetime(1899, 12, 30)
NS = {
    "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "rel": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


def _col_to_idx(col_letters: str) -> int:
    idx = 0
    for ch in col_letters:
        idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return idx - 1


def _parse_xlsx_sheet_rows(zf: zipfile.ZipFile, sheet_name_target: str) -> list:
    wb_xml = ET.fromstring(zf.read("xl/workbook.xml"))
    rels_xml = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    rel_map = {
        rel.attrib["Id"]: rel.attrib["Target"]
        for rel in rels_xml.findall("{http://schemas.openxmlformats.org/package/2006/relationships}Relationship")
    }

    shared_strings = []
    if "xl/sharedStrings.xml" in zf.namelist():
        ss_xml = ET.fromstring(zf.read("xl/sharedStrings.xml"))
        for si in ss_xml.findall("main:si", NS):
            parts = [t.text or "" for t in si.findall(".//main:t", NS)]
            shared_strings.append("".join(parts))

    target_path = None
    for sh in wb_xml.findall(".//main:sheet", NS):
        if sh.attrib.get("name", "").strip().lower() == sheet_name_target.strip().lower():
            rid = sh.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
            tgt = rel_map[rid].lstrip("/")
            target_path = tgt if tgt.startswith("xl/") else f"xl/{tgt}"
            break

    if not target_path:
        raise ValueError(f"Sheet '{sheet_name_target}' not found in workbook.")

    sh_xml = ET.fromstring(zf.read(target_path))
    rows = []
    for row_el in sh_xml.findall(".//main:sheetData/main:row", NS):
        row_dict = {}
        for c in row_el.findall("main:c", NS):
            ref = c.attrib.get("r", "")
            m = re.match(r"([A-Za-z]+)(\d+)", ref)
            if not m:
                continue
            cidx = _col_to_idx(m.group(1))
            ctype = c.attrib.get("t")
            v_el = c.find("main:v", NS)
            if v_el is None or v_el.text is None:
                continue
            raw = v_el.text
            if ctype == "s":
                val = shared_strings[int(raw)]
            elif ctype == "e":
                val = None  # Excel error like #N/A or #NAME?
            else:
                try:
                    val = float(raw)
                except ValueError:
                    val = raw
            row_dict[cidx] = val
        if row_dict:
            rows.append(row_dict)
    return rows


def _to_iso_date(val) -> str:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        if val < 30000 or val > 70000:
            return None
        return (EXCEL_EPOCH + timedelta(days=int(round(val)))).strftime("%Y-%m-%d")
    s = str(val).strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return None


def _extract_index_series(zf: zipfile.ZipFile, sheet_name: str) -> dict:
    """
    Each pair of columns (A/B, C/D, E/F, G/H, I/J) holds [Date, Value] for:
      0/1: PX_LAST
      2/3: TRAIL_12M_EPS (LTM EPS)
      4/5: BEST_EPS 1BF (NTM EPS)
      6/7: BEST_EPS 2BF (N24M EPS)
      8/9: PE_RATIO (Bloomberg LTM P/E)
    Aligns all 5 series strictly by ISO date.
    """
    rows = _parse_xlsx_sheet_rows(zf, sheet_name)
    col_specs = [
        (0, 1, "px"),
        (2, 3, "ltm_eps"),
        (4, 5, "ntm_eps"),
        (6, 7, "n24m_eps"),
        (8, 9, "bbg_pe"),
    ]
    by_date = {}
    for r in rows:
        for d_col, v_col, key in col_specs:
            dt = _to_iso_date(r.get(d_col))
            v = r.get(v_col)
            if dt and isinstance(v, (int, float)) and v > 0:
                by_date.setdefault(dt, {})[key] = float(v)
    return by_date


def import_workbook(xlsx_path: str, out_csv_path: str):
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        ndx_data = _extract_index_series(zf, "NDX num")
        sox_data = _extract_index_series(zf, "SOX num")

    all_dates = sorted(set(ndx_data.keys()) | set(sox_data.keys()))
    os.makedirs(os.path.dirname(out_csv_path), exist_ok=True)
    fieldnames = [
        "date",
        "ndx_px",
        "ndx_ltm_eps",
        "ndx_ntm_eps",
        "ndx_n24m_eps",
        "ndx_bbg_pe",
        "sox_px",
        "sox_ltm_eps",
        "sox_ntm_eps",
        "sox_n24m_eps",
        "sox_bbg_pe",
    ]
    with open(out_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for dt in all_dates:
            n = ndx_data.get(dt, {})
            s = sox_data.get(dt, {})
            writer.writerow(
                {
                    "date": dt,
                    "ndx_px": round(n["px"], 4) if "px" in n else "",
                    "ndx_ltm_eps": round(n["ltm_eps"], 4) if "ltm_eps" in n else "",
                    "ndx_ntm_eps": round(n["ntm_eps"], 4) if "ntm_eps" in n else "",
                    "ndx_n24m_eps": round(n["n24m_eps"], 4) if "n24m_eps" in n else "",
                    "ndx_bbg_pe": round(n["bbg_pe"], 4) if "bbg_pe" in n else "",
                    "sox_px": round(s["px"], 4) if "px" in s else "",
                    "sox_ltm_eps": round(s["ltm_eps"], 4) if "ltm_eps" in s else "",
                    "sox_ntm_eps": round(s["ntm_eps"], 4) if "ntm_eps" in s else "",
                    "sox_n24m_eps": round(s["n24m_eps"], 4) if "n24m_eps" in s else "",
                    "sox_bbg_pe": round(s["bbg_pe"], 4) if "bbg_pe" in s else "",
                }
            )

    print(
        f"Imported {len(all_dates)} weekly rows ({all_dates[0]} ~ {all_dates[-1]}) "
        f"to {out_csv_path} (NDX={len(ndx_data)}, SOX={len(sox_data)})."
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python import_bloomberg_valuation.py <path_to_xlsx> [out_csv]")
        sys.exit(1)
    xlsx = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) >= 3 else os.path.join(os.path.dirname(__file__), "data", "bloomberg_valuation.csv")
    import_workbook(xlsx, out)
