import os, tempfile, unittest, time
from pathlib import Path
from secretary import db, config as cfg_mod, scanner, monitoring

class ScanMetricsTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); root=Path(self.tmp.name)
        self.cfg=dict(cfg_mod.DEFAULTS)
        self.cfg.update({
            'db_path':str(root/'s.db'),'watch_dir':str(root/'inbox'),'library_dir':str(root/'lib'),
            'reports_dir':str(root/'rep'),'models_dir':str(root/'models'),'file_stability_seconds':0,
        })
        for k in ['watch_dir','library_dir','reports_dir','models_dir']: Path(self.cfg[k]).mkdir(parents=True, exist_ok=True)
        db.init_db(self.cfg)

    def tearDown(self): self.tmp.cleanup()

    def test_scanner_skips_same_path_size_mtime_drift(self):
        f=Path(self.cfg['watch_dir'])/'a.mp4'; f.write_bytes(b'one')
        st=f.stat(); mid=db.insert_scanned(self.cfg,f,'fp1',st.st_size,st.st_mtime,'a','2026-01-01')
        # change file but keep it in DB at old size/mtime
        time.sleep(0.01)
        f.write_bytes(b'changed-bigger')
        # ensure DB still has old size/mtime for same path
        with db.connect(self.cfg) as conn:
            conn.execute("UPDATE meetings SET file_size=?, file_mtime=? WHERE id=?", (st.st_size, float(st.st_mtime), mid))
        sc=scanner.FolderScanner(); got=sc.scan(self.cfg)
        self.assertEqual(got, [])
        rows=db.list_meetings(self.cfg)
        self.assertEqual(len(rows), 1)
        self.assertEqual(int(rows[0]['id']), mid)

    def test_metrics_rotation(self):
        log=Path(self.tmp.name)/'metrics.jsonl'; log.write_text('x'*(1024*10), encoding='utf-8')
        self.cfg['logs_dir']=self.tmp.name
        monitoring._rotate_metrics_if_needed(log, max_bytes=1024, keep=2)
        self.assertTrue(log.with_name('metrics.jsonl.1').exists())


    def test_scanner_skips_same_size_mtime_hash_drift(self):
        from secretary.utils import fingerprint as fp_fn
        f=Path(self.cfg['watch_dir'])/'b.mp4'; f.write_bytes(b'orig')
        st=f.stat()
        real_fp = fp_fn(f, st.st_size, st.st_mtime_ns)
        db.insert_scanned(self.cfg,f,real_fp,st.st_size,st.st_mtime,'b','2026-01-01')
        with db.connect(self.cfg) as conn:
            conn.execute("UPDATE meetings SET file_hash='oldhash' WHERE source_path=?", (str(f.resolve()),))
        f.write_bytes(b'xxxx')
        os.utime(f, (st.st_atime, st.st_mtime))
        sc=scanner.FolderScanner(); got=sc.scan(self.cfg)
        self.assertEqual(got, [])

    def test_scanner_missing_old_hash_sets_drift_signal(self):
        f=Path(self.cfg['watch_dir'])/'c.mp4'; f.write_bytes(b'orig')
        st=f.stat(); fp='fp-c'
        db.insert_scanned(self.cfg,f,fp,st.st_size,st.st_mtime,'c','2026-01-01')
        with db.connect(self.cfg) as conn:
            conn.execute("UPDATE meetings SET file_hash=NULL, status='done' WHERE source_path=?", (str(f.resolve()),))
        f.write_bytes(b'new!')
        os.utime(f,(st.st_atime,st.st_mtime))
        sc=scanner.FolderScanner(); got=sc.scan(self.cfg)
        self.assertEqual(got, [])
        sig=db.kv_get(self.cfg,'last_scan_drift')
        self.assertIsNotNone(sig)

if __name__=='__main__': unittest.main()
