import sqlite3
import pickle

class Database:
    def __init__(self, path="global_identities.db"):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.cur = self.conn.cursor()
        self.cur.execute("""
            CREATE TABLE IF NOT EXISTS identities (
                global_id INTEGER PRIMARY KEY,
                data BLOB
            )
        """)
        self.conn.commit()

    def get_all(self):
        self.cur.execute("SELECT global_id, data FROM identities")
        return {gid: pickle.loads(blob) for gid, blob in self.cur.fetchall()}

    def save(self, gid, data):
        self.cur.execute(
            "INSERT OR REPLACE INTO identities VALUES (?,?)",
            (gid, pickle.dumps(data))
        )
        self.conn.commit()
