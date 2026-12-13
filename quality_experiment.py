from pathlib import Path
import csv,time
import cv2,numpy as np
from quality import measures,adaptive
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    out=Path('results'); out.mkdir(exist_ok=True)
    rng=np.random.default_rng(42); rows=[]
    for i in range(100):
        split='train' if i<70 else 'validation' if i<85 else 'test'
        img=np.full((100,640),240,np.uint8)
        cv2.putText(img,'Document archive page %03d'%i,(15,60),cv2.FONT_HERSHEY_SIMPLEX,1,30,2,cv2.LINE_AA)
        condition=['clean','low contrast','noise','blur'][i%4]
        if condition=='low contrast': img=(img.astype(float)*.25+120).astype(np.uint8)
        if condition=='noise': img=np.clip(img.astype(float)+rng.normal(0,18,img.shape),0,255).astype(np.uint8)
        if condition=='blur': img=cv2.GaussianBlur(img,(9,9),2)
        start=time.perf_counter(); processed,steps=adaptive(img); ms=(time.perf_counter()-start)*1000
        rows.append(dict(id=i,split=split,condition=condition,method='+'.join(steps),ms=ms,**{'before_'+k:v for k,v in measures(img).items()},**{'after_'+k:v for k,v in measures(processed).items()}))
        if i in range(85,89): cv2.imwrite(str(out/f'sample_{i}.png'),np.vstack([img,processed]))
    with (out/'quality.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    test=[r for r in rows if r['split']=='test']; x=np.arange(4); labels=['clean','low contrast','noise','blur']
    for key in ['contrast','noise_proxy','sharpness']:
        fig,ax=plt.subplots();
        for j,prefix in enumerate(['before_','after_']): ax.bar(x+(j-.5)*.35,[np.mean([r[prefix+key] for r in test if r['condition']==c]) for c in labels],.35,label=prefix[:-1])
        ax.set_xticks(x,labels);ax.set_title(key+' — held-out document images');ax.legend();fig.tight_layout();fig.savefig(out/(key+'.png'));plt.close(fig)
    print('Quality experiment complete; no OCR accuracy measured.')
if __name__=='__main__':main()
