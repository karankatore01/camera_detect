import numpy as np
from scipy.spatial.distance import cosine
from database import Database
from utils import HomographyUtils
import config

class GlobalRegistry:
    def __init__(self):
        self.db = Database()
        self.data = self.db.get_all()
        self.next_id = max(self.data.keys())+1 if self.data else 1
        self.local_map = {}

    def resolve(self, cam, local_id, emb, ts, box, active_ids):
        key = (cam, local_id)
        if key in self.local_map:
            gid = self.local_map[key]
            self._update(gid, cam, local_id, emb, ts, box)
            return gid

        best_gid, best_score = None, 0.0

        for gid, info in self.data.items():
            if gid in active_ids:
                continue
            if f"cam_{cam}" in info:
                continue

            last_ts = max(v["timestamps"][-1] for v in info.values())
            if abs(ts - last_ts) > config.OFFSET_TOLERANCE:
                continue

            gallery = []
            for v in info.values():
                gallery += v["embeddings"]

            sim = max(1 - cosine(emb, g) for g in gallery)
            if sim < config.SIMILARITY_THRESHOLD:
                continue

            score = sim
            for k,v in info.items():
                dist = HomographyUtils.spatial_distance(box, v["last_box"], cam, int(k[-1]))
                if dist is not None and dist < 60:
                    score += 0.05

            if score > best_score:
                best_score, best_gid = score, gid

        gid = best_gid if best_gid else self.next_id
        if gid == self.next_id:
            self.next_id += 1

        self.local_map[key] = gid
        self._update(gid, cam, local_id, emb, ts, box)
        return gid

    def _update(self, gid, cam, local_id, emb, ts, box):
        if gid not in self.data:
            self.data[gid] = {}
        key = f"cam_{cam}"
        if key not in self.data[gid]:
            self.data[gid][key] = {
                "embeddings": [],
                "timestamps": [],
            }
        d = self.data[gid][key]
        d["embeddings"].append(emb)
        d["timestamps"].append(ts)
        d["last_box"] = box
        d["embeddings"] = d["embeddings"][-config.MAX_EMBEDDINGS_PER_PERSON:]
        self.db.save(gid, self.data[gid])
