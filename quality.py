
import cv2
import numpy as np

def measures(gray):
    gray = np.asarray(gray, dtype=np.uint8)
    residual = gray.astype(float)-cv2.medianBlur(gray,3).astype(float)
    return {'contrast':float(gray.std()), 'sharpness':float(cv2.Laplacian(gray,cv2.CV_64F).var()), 'noise_proxy':float(np.median(np.abs(residual)))}

def adaptive(gray):
    m=measures(gray)
    out=gray.copy(); steps=[]
    if m['noise_proxy']>4:
        out=cv2.medianBlur(out,3); steps.append('median')
    if m['contrast']<35:
        out=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(out); steps.append('CLAHE')
    return out, steps or ['original']

def entropy(probabilities):
    p=np.asarray(probabilities,dtype=float)
    if p.ndim<1 or p.shape[-1]<2 or np.any(p<0) or not np.allclose(p.sum(axis=-1),1):
        raise ValueError('Expected normalized probability distributions')
    return -np.sum(p*np.log(np.clip(p,1e-12,1)),axis=-1)/np.log(p.shape[-1])

def edit_distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1): new.append(min(new[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=new
    return row[-1]

def cer(refs,preds):
    if len(refs)!=len(preds) or not sum(map(len,refs)): raise ValueError('Invalid references')
    return sum(edit_distance(a,b) for a,b in zip(refs,preds))/sum(map(len,refs))

if __name__=='__main__':
    assert edit_distance('abc','adc')==1
    assert np.isclose(entropy([.5,.5]),1)
    assert np.isclose(cer(['abc'],['adc']),1/3)
    print('Unit checks passed')
