"""Provenance ledger: every standards-derived number carries provenance."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Iterable

from cgl.grade.mapper import Provenance, iso_ri, iso_r_pct, astm_d610


class ProvisionalNotAcknowledgedError(RuntimeError):
    """A final report was requested while provisional thresholds are unacknowledged."""


@dataclass
class LedgerEntry:
    source: str
    standard: str
    edition: str
    table: str
    method: str
    values_hash: str
    warning: str = ""
    high_impact_unverified: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "standard": self.standard,
            "edition": self.edition,
            "table": self.table,
            "method": self.method,
            "values_hash": self.values_hash,
            "warning": self.warning,
            "high_impact_unverified": list(self.high_impact_unverified),
        }


@dataclass
class ProvenanceLedger:
    entries: list[LedgerEntry] = field(default_factory=list)

    def add_provenance(self, prov: Provenance | dict[str, Any], source: str) -> None:
        if isinstance(prov, Provenance):
            d = prov.to_dict()
            warning = prov.warning_text
            high = list(d.get("high_impact_unverified", []))
        else:
            d = dict(prov)
            warning = ""
            if d.get("edition") == "provisional":
                warning = "PROVISIONAL thresholds — verify against purchased edition."
            high = list(d.get("high_impact_unverified", []))
        self.entries.append(
            LedgerEntry(
                source=source,
                standard=str(d.get("standard", "")),
                edition=str(d.get("edition", "")),
                table=str(d.get("table", "")),
                method=str(d.get("method", "")),
                values_hash=str(d.get("values_hash", "")),
                warning=warning,
                high_impact_unverified=high,
            )
        )

    @property
    def has_provisional(self) -> bool:
        return any(e.edition == "provisional" for e in self.entries)

    def warnings(self) -> list[str]:
        return [e.warning for e in self.entries if e.edition == "provisional"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "entries": [e.to_dict() for e in self.entries],
            "has_provisional": self.has_provisional,
            "warnings": self.warnings(),
        }


def provenance_for_all_mappers() -> list[tuple[str, Provenance]]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ri = iso_ri(0.0).provenance
        rp = iso_r_pct(0.0).provenance
        d610 = astm_d610(0.0).provenance
    return [("iso_ri", ri), ("iso_r_pct", rp), ("astm_d610", d610)]


def build_provenance_ledger(run_records: Iterable[dict[str, Any]]) -> ProvenanceLedger:
    ledger = ProvenanceLedger()
    for rec in run_records:
        run_id = rec.get("run_id", "unknown")
        prov = rec.get("provenance")
        if prov:
            ledger.add_provenance(prov, f"run:{run_id}")
    if not ledger.entries:
        for name, prov in provenance_for_all_mappers():
            ledger.add_provenance(prov, name)
    return ledger


def require_acknowledge_provisional(
    ledger: ProvenanceLedger,
    acknowledge_provisional: bool,
) -> None:
    if ledger.has_provisional and not acknowledge_provisional:
        raise ProvisionalNotAcknowledgedError(
            "Provenance ledger contains provisional thresholds. Set "
            "acknowledge_provisional=true in the run config (or pass "
            "--acknowledge-provisional) before writing a final report."
        )
