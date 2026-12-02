from concurrent.futures import ThreadPoolExecutor
from ..journal import FastJournal

def test_initialization_reads_one_atomic_snapshot_during_active_writes(tmp_path):
    path=tmp_path/'jobs.sqlite';j=FastJournal(path,30)
    def writes():
        for i in range(300):
            j.reserve(str(i),.0001,dict(i=i));j.mark_sent(str(i));j.finish(str(i),dict(status='valid'),cost=.00001)
    with ThreadPoolExecutor(1) as pool:
        future=pool.submit(writes)
        for _ in range(80):FastJournal(path,30)
        future.result()
    assert FastJournal(path,30).report()['states']=={'complete':300}

def test_startup_lock_prevents_writer_between_sum_and_cached_totals(tmp_path,monkeypatch):
    import sqlite3
    from contextlib import contextmanager
    path=tmp_path/'deterministic.sqlite';FastJournal(path,30)
    original=FastJournal._db;attempted=[]
    class Cursor:
        def __init__(self,cursor):self.cursor=cursor
        def fetchone(self):
            value=self.cursor.fetchone();other=sqlite3.connect(path,timeout=0)
            try:
                other.execute('BEGIN IMMEDIATE')
                other.execute("INSERT INTO jobs VALUES ('other',1000,1000,'complete','{}','{}')")
                other.execute('UPDATE totals SET settled=settled+1000,n=n+1 WHERE id=1');other.commit();attempted.append('wrote')
            except sqlite3.OperationalError as exc:
                assert 'locked' in str(exc);attempted.append('locked')
            finally:other.close()
            return value
    class Proxy:
        def __init__(self,c):self.c=c
        def execute(self,sql,*args):
            cursor=self.c.execute(sql,*args)
            return Cursor(cursor) if sql.startswith('SELECT COALESCE(SUM') else cursor
    @contextmanager
    def wrapped(self):
        with original(self) as c:yield Proxy(c)
    monkeypatch.setattr(FastJournal,'_db',wrapped)
    FastJournal(path,30)
    assert attempted==['locked']
