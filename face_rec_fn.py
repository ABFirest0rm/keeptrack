"""Face recognition. Input frames must be BGR (OpenCV convention)."""
import numpy as np
import torch

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

def recognize_faces(face_rec_model, frame, face_db, name_map, conf=0.6, device=device):
    faces = face_rec_model.get(frame)
    if not faces:
        return np.empty((0,5),np.float32), np.empty(0,dtype=str), np.empty(0,np.float32)
    # Keep original face indexes throughout filtering. Gallery rows are NOT face indexes.
    embeddings=torch.as_tensor(np.array([f.normed_embedding for f in faces]),dtype=torch.float32,device=face_db.device)
    similarities=face_db @ embeddings.T
    scores, indices=similarities.max(dim=0)
    scores=scores.detach().cpu().numpy(); indices=indices.detach().cpu().numpy()
    best={}
    for fi in np.flatnonzero(scores > conf):
        name=str(name_map[indices[fi]])
        if name not in best or scores[fi] > scores[best[name]]:
            best[name]=int(fi)
    selected=sorted(best.values())
    if not selected:
        return np.empty((0,5),np.float32), np.empty(0,dtype=str), np.empty(0,np.float32)
    boxes=np.array([faces[i].bbox for i in selected],np.float32)
    return (np.column_stack((boxes,-np.ones(len(selected),np.float32))),
            np.array([str(name_map[indices[i]]) for i in selected]),scores[selected])
