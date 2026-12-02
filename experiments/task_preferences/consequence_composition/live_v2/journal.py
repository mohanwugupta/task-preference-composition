"""O(1) transactional totals for the source at-most-once SQLite journal schema."""

import sqlite3
from contextlib import contextmanager
from utility_engineering_replication.budget import Journal, units, SCALE
from ..common import canonical


class FastJournal(Journal):
    @contextmanager
    def _db(self):
        c = sqlite3.connect(self.path, timeout=90, isolation_level="EXCLUSIVE")
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=FULL")
        try:
            with c:
                yield c
        finally:
            c.close()

    def __init__(self, path, cap):
        from pathlib import Path
        super().__init__(Path(path).resolve(), cap=cap)
        with self._db() as c:
            c.execute("BEGIN IMMEDIATE")
            c.execute(
                "CREATE TABLE IF NOT EXISTS totals (id INTEGER PRIMARY KEY, settled INTEGER, reserved INTEGER, n INTEGER)"
            )
            calculated = c.execute(
                "SELECT COALESCE(SUM(COALESCE(cost,0)),0),COALESCE(SUM(CASE WHEN cost IS NULL THEN bound ELSE 0 END),0),COUNT(*) FROM jobs"
            ).fetchone()
            old = c.execute(
                "SELECT settled,reserved,n FROM totals WHERE id=1"
            ).fetchone()
            if old and old != calculated:
                raise ValueError("Journal cached totals differ from source rows")
            c.execute("INSERT OR IGNORE INTO totals VALUES (1,?,?,?)", calculated)

    def reserve(self, job_id, bound, request):
        amount = units(bound)
        payload = canonical(request)
        with self._db() as c:
            c.execute("BEGIN IMMEDIATE")
            old = c.execute(
                "SELECT request,bound FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
            if old:
                if old != (payload, amount):
                    raise ValueError("Request identity changed on resume")
                return
            settled, reserved = c.execute(
                "SELECT settled,reserved FROM totals WHERE id=1"
            ).fetchone()
            if amount <= 0 or settled + reserved + amount > self.cap:
                raise ValueError("Insufficient total authorized budget; no dispatch")
            c.execute(
                "INSERT INTO jobs VALUES (?,?,NULL,?, ?,NULL)",
                (job_id, amount, "reserved", payload),
            )
            c.execute(
                "UPDATE totals SET reserved=reserved+?,n=n+1 WHERE id=1", (amount,)
            )

    def finish(self, job_id, response, cost):
        over = False
        with self._db() as c:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute(
                "SELECT bound,state FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
            if not row or row[1] != "sent":
                raise ValueError("Only a sent request settles once")
            charge = units(cost) if cost is not None else None
            over = charge is not None and charge > row[0]
            state = (
                "overrun" if over else "complete" if charge is not None else "unknown"
            )
            c.execute(
                "UPDATE jobs SET response=?,cost=?,state=? WHERE id=?",
                (canonical(response), charge, state, job_id),
            )
            if charge is not None:
                c.execute(
                    "UPDATE totals SET reserved=reserved-?,settled=settled+? WHERE id=1",
                    (row[0], charge),
                )
        if over:
            raise ValueError(
                "Actual charge exceeded reservation; charge retained and collection stopped"
            )

    def report(self):
        with self._db() as c:
            settled, reserved, n = c.execute(
                "SELECT settled,reserved,n FROM totals WHERE id=1"
            ).fetchone()
            states = dict(c.execute("SELECT state,COUNT(*) FROM jobs GROUP BY state"))
        return dict(
            cap=self.cap / SCALE,
            settled=settled / SCALE,
            reserved=reserved / SCALE,
            remaining=(self.cap - settled - reserved) / SCALE,
            n_jobs=n,
            states=states,
        )
