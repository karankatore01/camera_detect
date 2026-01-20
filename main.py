import cv2, time, torch
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import config
from reid_fastreid import FastReIDExtractor
from matching import GlobalRegistry

def main():
    caps = [cv2.VideoCapture(config.VIDEO_A_PATH),
            cv2.VideoCapture(config.VIDEO_B_PATH)]

    detector = YOLO(config.YOLO_MODEL_PATH)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    reid = FastReIDExtractor(config.FASTREID_CONFIG, config.FASTREID_WEIGHTS, device)
    trackers = [DeepSort(max_age=150, n_init=2,nms_max_overlap=1.0) for _ in caps]
    registry = GlobalRegistry()

    while True:
        for cam_id, cap in enumerate(caps):
            ret, frame = cap.read()
            if not ret:
                return

            res = detector(frame, conf=0.3)[0]
            boxes = []
            dets = []

            for b in res.boxes:
                if int(b.cls[0]) != 0:
                    continue
                x1,y1,x2,y2 = map(int, b.xyxy[0])
                if y2-y1 < config.MIN_PERSON_HEIGHT:
                    continue
                boxes.append([x1,y1,x2,y2])
                dets.append(([x1,y1,x2-x1,y2-y1], float(b.conf[0]), "person"))

            embeds = reid.extract(frame, boxes)
            tracks = trackers[cam_id].update_tracks(dets, embeds=embeds)

            ts = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            active_ids = set()

            for t, box, emb in zip(tracks, boxes, embeds):
                if not t.is_confirmed():
                    continue
                gid = registry.resolve(cam_id, t.track_id, emb, ts, box, active_ids)
                active_ids.add(gid)
                cv2.rectangle(frame,(box[0],box[1]),(box[2],box[3]),(0,255,0),2)
                cv2.putText(frame,f"ID {gid}",(box[0],box[1]-10),
                            cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)

            cv2.imshow(f"Cam {cam_id}", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

main()