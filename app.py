from pathlib import Path
import time
import gradio as gr
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from uncertainty import recognize_with_uncertainty

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results'

def read(name, **kwargs):
    try: return pd.read_csv(RESULTS/name, **kwargs)
    except (OSError, ValueError): return pd.DataFrame()

METRICS=read('metrics.csv',index_col=0)
OBS=read('observations.csv')
if OBS.empty:
    OBS=read('predictions.csv')
QUALITY=read('quality.csv')

def value(key, percent=False):
    try:
        v=float(METRICS.loc[key,'after'])
        return (f'{v:.2%}' if percent else f'{v:.3f}') if np.isfinite(v) else '—'
    except (KeyError, ValueError, TypeError): return '—'

def figure(title,x='',y=''):
    fig,ax=plt.subplots(figsize=(7,3.5),facecolor='#101c30')
    ax.set_facecolor('#101c30'); ax.set_title(title,color='#e2e8f0'); ax.set_xlabel(x,color='#b8c8dc'); ax.set_ylabel(y,color='#b8c8dc'); ax.tick_params(colors='#b8c8dc'); ax.grid(alpha=.15)
    for s in ax.spines.values(): s.set_color('#40516a')
    return fig,ax

def finish(fig,ax):
    if ax.get_legend_handles_labels()[0]: ax.legend(labelcolor='#e2e8f0',facecolor='#17263c',fontsize=8)
    fig.tight_layout(); plt.close(fig); return fig

def empty(ax): ax.text(.5,.5,'Veri bulunamadı / yetersiz veri',transform=ax.transAxes,ha='center',color='#b8c8dc')

def inspect(image):
    if image is None: return None,pd.DataFrame(),None,'Görüntü seçiniz.'
    start=time.perf_counter()
    g=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY) if image.ndim==3 else image
    g=np.asarray(g,dtype=np.uint8)
    residual=g.astype(float)-cv2.medianBlur(g,3).astype(float)
    m={'Kontrast':g.std(),'Keskinlik (Laplacian)':cv2.Laplacian(g,cv2.CV_64F).var(),'Gürültü göstergesi':np.median(abs(residual)),'Parlaklık':g.mean()}
    elapsed=(time.perf_counter()-start)*1000
    fig,ax=figure('Piksel dağılımı','Yoğunluk','Piksel sayısı'); ax.hist(g.ravel(),bins=64,range=(0,256),color='#38bdf8')
    return g,pd.DataFrame({'Ölçüt':list(m),'Değer':[round(float(v),3) for v in m.values()]}),finish(fig,ax),f'{g.shape[1]} × {g.shape[0]} px · Ölçüm: {elapsed:.2f} ms'

def archive_plot(kind, selection='Tümü', bins=10):
    fig,ax=figure(kind)
    if not {'method','correct','confidence','entropy'}.issubset(OBS.columns): empty(ax); return finish(fig,ax)
    data=OBS if selection=='Tümü' else OBS[OBS.method==selection]
    if data.empty: empty(ax)
    colors=['#38bdf8','#fbbf24','#a78bfa','#34d399']
    if kind in ['ROC','Kalibrasyon']: ax.plot([0,1],[0,1],'--',color='#94a3b8',label='Referans'); ax.set(xlim=(0,1),ylim=(0,1))
    for i,(method,g) in enumerate(data.groupby('method')):
        g=g.dropna(subset=['correct','confidence','entropy']); color=colors[i%4]
        if g.empty: continue
        if kind=='ROC':
            error=1-g.correct
            if error.nunique()!=2: continue
            for j,(name,s) in enumerate([('Güven',1-g.confidence),('Entropi',g.entropy)]):
                x,y,_=roc_curve(error,s); ax.plot(x,y,color=color,linestyle=['-','--'][j],label=f'{method} {name}: {roc_auc_score(error,s):.3f}')
        elif kind=='Kalibrasyon':
            b=g.groupby(pd.cut(g.confidence,np.linspace(0,1,int(bins)+1),include_lowest=True),observed=True).agg(c=('confidence','mean'),a=('correct','mean'),n=('correct','size'))
            ax.plot(b.c,b.a,color=color,label=method); ax.scatter(b.c,b.a,s=b.n*3,color=color)
        else:
            col='confidence' if kind=='Güven dağılımı' else 'entropy'
            for j,(correct,h) in enumerate(g.groupby('correct')): ax.hist(h[col],bins=int(bins),alpha=.45,density=True,color=colors[(i*2+j)%4],label=f'{method} / {"doğru" if correct else "hata"}')
    labels={'ROC':('Yanlış pozitif oranı','Doğru pozitif oranı'),'Kalibrasyon':('Ortalama güven','Gözlenen doğruluk')}
    x,y=labels.get(kind,(kind,'Yoğunluk')); ax.set_xlabel(x,color='#b8c8dc'); ax.set_ylabel(y,color='#b8c8dc'); return finish(fig,ax)

def quality_plot(metric, split):
    fig,ax=figure('Arşiv kalite karşılaştırması','Koşul',metric)
    cols=[f'before_{metric}',f'after_{metric}']
    if not set(cols+['condition','split']).issubset(QUALITY.columns): empty(ax); return finish(fig,ax)
    g=QUALITY if split=='Tümü' else QUALITY[QUALITY.split==split]
    if g.empty: empty(ax)
    else: g.groupby('condition')[cols].mean().plot.bar(ax=ax,rot=0,color=['#38bdf8','#fbbf24'])
    return finish(fig,ax)


ABLATION_FILE = 'ablation_robustness_metrics.csv'
CONDITIONS = {'clean':'Temiz', 'low_contrast':'Düşük kontrast', 'noise':'Gürültü', 'combined':'Birleşik'}
METHODS = {'baseline':'Temel', 'without_median':'Medyan yok', 'without_clahe':'CLAHE yok', 'full_adaptive':'Tam adaptif'}
ABLATION_METRICS = [('accuracy','Tam eşleşme doğruluğu (%)',100), ('character_error_rate','Karakter hata oranı (%)',100), ('roc_auc_entropy','Entropi ROC-AUC',1), ('ECE','Kalibrasyon hatası (ECE)',1), ('changed_images','Değiştirilen görüntü sayısı',1)]

def ablation_dashboard(condition='Tümü'):
    df = read(ABLATION_FILE)
    required = {'condition','method','samples'} | {m[0] for m in ABLATION_METRICS}
    valid = not df.empty and required.issubset(df.columns)
    if valid:
        df = df[df.condition.isin(CONDITIONS) & df.method.isin(METHODS)].copy()
        if condition != 'Tümü':
            df = df[df.condition.map(CONDITIONS)==condition]
    plots = []
    for key, label, scale in ABLATION_METRICS:
        fig, ax = figure(label, 'Görüntü koşulu', label)
        if not valid or df.empty:
            empty(ax)
        else:
            conditions = [c for c in CONDITIONS if c in df.condition.values]
            x = np.arange(len(conditions)); width = .19
            colors = ['#94a3b8','#38bdf8','#fbbf24','#34d399']
            missing = False
            for i, (method, name) in enumerate(METHODS.items()):
                vals = pd.to_numeric(df[df.method==method].groupby('condition')[key].mean().reindex(conditions),errors='coerce').to_numpy()*scale
                positions = x + (i-1.5)*width
                bars = ax.bar(positions, vals, width, color=colors[i], label=name)
                for pos, val in zip(positions, vals):
                    if not np.isfinite(val):
                        missing = True
                        ax.annotate('N/A',(pos,0),xytext=(0,3),textcoords='offset points',ha='center',fontsize=7,color='#e2e8f0',rotation=90)
                    else:
                        txt = f'{val:.1f}' if scale==100 else (f'{val:.0f}' if key=='changed_images' else f'{val:.3f}')
                        ax.annotate(txt,(pos,val),xytext=(0,3),textcoords='offset points',ha='center',fontsize=7,color='#e2e8f0',rotation=90)
            ax.set_xticks(x, [CONDITIONS[c] for c in conditions]); ax.margins(y=.25)
            if key=='roc_auc_entropy': ax.axhline(.5,ls='--',color='#e2e8f0',alpha=.6,label='Rastgele: 0.5')
            if key in ('accuracy','character_error_rate','roc_auc_entropy','ECE'): ax.set_ylim(bottom=0,top=max(ax.get_ylim()[1],.6 if key=='roc_auc_entropy' else .01))
        plots.append(finish(fig,ax))
    if not valid:
        return (*plots,pd.DataFrame(), '⚠ Sonuç dosyası eksik veya geçersiz. `python ablation_robustness.py` çalıştırın. Beklenen dosya: `results/ablation_robustness_metrics.csv`.')
    table = df[['condition','method','samples','changed_images','accuracy','character_error_rate','roc_auc_entropy','ECE']].copy()
    table['condition']=table.condition.map(CONDITIONS); table['method']=table.method.map(METHODS)
    for key in ['accuracy','character_error_rate']: table[key]=(pd.to_numeric(table[key],errors='coerce')*100).round(2)
    for key in ['roc_auc_entropy','ECE']: table[key]=pd.to_numeric(table[key],errors='coerce').map(lambda v: f'{v:.4f}' if np.isfinite(v) else 'N/A')
    table.columns=['Koşul','Yöntem','Örnek','Değişen','Doğruluk (%)','CER (%)','Entropi AUC','ECE']
    notes=[]
    for c in CONDITIONS:
        g=df[df.condition==c].set_index('method')
        if {'baseline','full_adaptive'}.issubset(g.index):
            b=g.loc['baseline']; a=g.loc['full_adaptive']
            notes.append(f"**{CONDITIONS[c]}:** Doğruluk %{100*b.accuracy:.2f} → %{100*a.accuracy:.2f}; CER %{100*b.character_error_rate:.2f} → %{100*a.character_error_rate:.2f}; değişen görüntü: {int(a.changed_images)}/{int(a.samples)}.")
    return (*plots,table,'### Sonuç özeti\n\n'+'\n\n'.join(notes)+'\n\nN/A: ROC-AUC, doğru ve hatalı tahminlerin ikisi de bulunmadığında tanımsızdır. Doğruluk ve AUC için yüksek, CER ve ECE için düşük değer tercih edilir. Grafikler kaydedilmiş deney sonuçlarını gösterir; yeni OCR deneyi çalıştırmaz.')

CSS=''' .gradio-container {max-width:1440px!important;margin:auto!important;} #hero {background:linear-gradient(120deg,#101b35,#123d52);border:1px solid #31536d;border-radius:24px;padding:30px;color:#e6f7ff;} #hero h1 {font-size:42px;letter-spacing:5px;color:#fff;} .metric {background:linear-gradient(145deg,#14243b,#101a2d);border:1px solid #31465f;border-radius:18px;padding:20px;color:#dcecff;} .metric strong {font-size:30px;color:#67e8f9;} .metric small {color:#a9bdd4;} .diagram {display:flex;flex-wrap:wrap;gap:12px;align-items:center;padding:20px;background:#101c30;border-radius:18px;color:#e2e8f0;} .node {border:1px solid #3b647d;padding:16px;border-radius:12px;flex:1;min-width:120px;text-align:center;} .node svg {width:42px;height:42px;display:block;margin:0 auto 10px;} '''

def cards():
    return '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px">'+''.join(f'<div class="metric"><small>{label}</small><br><strong>{value(key,p)}</strong><br><small>Arşiv · işlem sonrası</small></div>' for label,key,p in [('Tam eşleşme','accuracy',True),('Güven','mean_confidence',True),('ECE','ECE',False),('ROC-AUC','roc_auc_confidence',False)])+'</div>'

def diagram():
    icons=['<rect x="5" y="3" width="22" height="26" rx="3"/><path d="M10 10h12M10 16h12M10 22h8"/>','<path d="M4 25V7M4 25h25M8 20l6-8 6 5 8-10"/>','<circle cx="16" cy="16" r="12"/><path d="M16 8v16M8 16h16"/>','<path d="M4 27V5M4 27h24M8 22l7-6 6 2 7-12"/>']
    return '<div class="diagram">'+''.join(f'<div class="node"><svg viewBox="0 0 32 32" fill="none" stroke="#67e8f9" stroke-width="2">{icon}</svg>{label}</div>' for icon,label in zip(icons,['Belge görüntüsü','Kalite ölçümü','Önerilen OCR mimarisi','Arşiv güvenilirlik analizi']))+'</div>'

def analyze_model_image(image, ground_truth):

    if image is None:
        raise gr.Error("Lütfen bir görüntü yükleyin.")

    metrics = recognize_with_uncertainty(image)

    if ground_truth:
        metrics["ground_truth"] = ground_truth
        metrics["correct"] = metrics["text"] == ground_truth

    return (
        metrics["text"],
        metrics["confidence"],
        metrics["character_confidence"],
        metrics["normalized_entropy"],
        metrics
    )

with gr.Blocks(title='AVARITIA Studio') as demo:
    gr.HTML('<div id="hero"><small>RESEARCH STUDIO / 03</small><h1>AVARITIA</h1><p>Belge görüntü kalitesi · Belirsizlik · Bilimsel değerlendirme</p><small>● Yerel araştırma paneli | Arşiv verileri, canlı kalite ölçümü</small></div>')
    with gr.Tab('01 · Ana Panel'):
        gr.HTML(cards()); gr.HTML(diagram())
        gr.Markdown('### Veri durumu\n'+ ' · '.join(f'{n}: {"hazır" if not d.empty else "eksik"}' for n,d in [('Ölçümler',METRICS),('Gözlemler',OBS),('Kalite',QUALITY)]))
        with gr.Row(): gr.Plot(archive_plot('ROC')); gr.Plot(archive_plot('Kalibrasyon'))
        gr.Dataframe(METRICS.reset_index(),interactive=False,label='Arşiv ölçümleri')
    with gr.Tab('02 · Görüntü Analizi'):
        gr.Markdown('### Canlı kalite ölçümü\nSıradan belge görüntüsü yükleyin. Ölçümler otomatik güncellenir; OCR çalıştırılmaz.')
        with gr.Row(): image=gr.Image(type='numpy',label='Orijinal belge'); gray=gr.Image(label='Gri tonlama',interactive=False)
        with gr.Row(): table=gr.Dataframe(interactive=False,label='Kalite göstergeleri'); hist=gr.Plot()
        status=gr.Textbox(interactive=False,label='Ölçüm bilgisi'); run=gr.Button('Yeniden ölç',variant='primary')
        image.change(inspect,image,[gray,table,hist,status]); run.click(inspect,image,[gray,table,hist,status])
    with gr.Tab("03 · Model Laboratuvarı"):

        gr.Markdown("""
        # CRNN-CTC Laboratuvarı

        Model tahminlerinin güvenilirlik ve
        belirsizlik analizi.
        """)

        with gr.Row():

            with gr.Column():

                image_input = gr.Image(
                    label="Giriş görüntüsü",
                    type="pil"
                )

                ground_truth = gr.Textbox(
                    label="Gerçek metin (isteğe bağlı)"
                )

                analyze_btn = gr.Button(
                    "Tahmini analiz et",
                    variant="primary"
                )

            with gr.Column():

                prediction = gr.Textbox(
                    label="Model tahmini",
                    interactive=False
                )

                confidence = gr.Slider(
                    minimum=0,
                    maximum=1,
                    step=0.0001,
                    label="Dizi güveni (CTC)",
                    interactive=False
                )

                char_confidence = gr.Slider(
                    minimum=0,
                    maximum=1,
                    step=0.0001,
                    label="Karakter güveni",
                    interactive=False
                )

                entropy = gr.Slider(
                    minimum=0,
                    maximum=1,
                    step=0.0001,
                    label="Normalize edilmiş entropi",
                    interactive=False
                )

        result = gr.JSON(
            label="Detaylı analiz sonuçları"
        )

        analyze_btn.click(
            fn=analyze_model_image,
            inputs=[
                image_input,
                ground_truth
            ],
            outputs=[
                prediction,
                confidence,
                char_confidence,
                entropy,
                result
            ]
        )
    with gr.Tab('04 · Güvenilirlik'):
        gr.Markdown('### Etkileşimli arşiv grafikleri\nÖnce/sonra seçimi ve histogram veya kalibrasyon aralıklarını değiştirin.')
        with gr.Row(): kind=gr.Dropdown(['ROC','Kalibrasyon','Güven dağılımı','Entropi dağılımı'],value='ROC',label='Grafik'); selection=gr.Radio(['Tümü','before','after'],value='Tümü',label='Arşiv koşulu'); bins=gr.Slider(5,30,value=10,step=1,label='Aralık sayısı')
        plot=gr.Plot(archive_plot('ROC'))
        for control in [kind,selection,bins]: control.change(archive_plot,[kind,selection,bins],plot)
        gr.Markdown('ROC-AUC 0,5 rastgele sıralama referansıdır. ECE güven ve gözlenen doğruluk arasındaki ağırlıklı farktır. Düşük entropi doğruluğu garanti etmez.')
    with gr.Tab('05 · Deneyler'):
        with gr.Row(): metric=gr.Dropdown(['contrast','sharpness','noise_proxy'],value='contrast',label='Ölçüt'); split=gr.Radio(['test','train','val','Tümü'],value='test',label='Veri bölümü')
        qp=gr.Plot(quality_plot('contrast','test'))
        for control in [metric,split]: control.change(quality_plot,[metric,split],qp)
        gr.Markdown('## Ablasyon ve dayanıklılık analizi\nAynı test görüntülerinde dört ön işleme konfigürasyonu karşılaştırılır. Medyan yok: yalnız koşullu CLAHE; CLAHE yok: yalnız koşullu medyan filtre.')
        with gr.Row():
            ab_condition=gr.Dropdown(['Tümü',*CONDITIONS.values()],value='Tümü',label='Görüntü koşulu')
            ab_refresh=gr.Button('Sonuçları yenile',variant='primary')
        initial=ablation_dashboard()
        with gr.Row():
            ab_accuracy=gr.Plot(value=initial[0]); ab_cer=gr.Plot(value=initial[1])
        with gr.Row():
            ab_auc=gr.Plot(value=initial[2]); ab_ece=gr.Plot(value=initial[3])
        ab_changed=gr.Plot(value=initial[4])
        ab_table=gr.Dataframe(value=initial[5],interactive=False,label='Ablasyon karşılaştırma tablosu')
        ab_notes=gr.Markdown(initial[6])
        ab_outputs=[ab_accuracy,ab_cer,ab_auc,ab_ece,ab_changed,ab_table,ab_notes]
        ab_condition.change(ablation_dashboard,ab_condition,ab_outputs)
        ab_refresh.click(ablation_dashboard,ab_condition,ab_outputs)
        with gr.Accordion('Orijinal deney grafikleri',open=False):
            with gr.Row():
                for name in ['contrast.png','noise_proxy.png','confidence_distribution.png','entropy_distribution.png']:
                    if (RESULTS/name).is_file(): gr.Image(str(RESULTS/name),label=name,interactive=False)
    with gr.Tab('06 · Raporlar'):
        gr.Markdown('### Mevcut deney dosyaları\nEksik dosyalar uygulamanın açılmasını engellemez.')
        for name in ['metrics.csv','observations.csv','quality.csv','calibration_before.csv','calibration_after.csv','ablation_metrics.csv','ablation_predictions.csv','ablation_robustness_metrics.csv','ablation_robustness_predictions.csv']:
            if (RESULTS/name).is_file(): gr.File(str(RESULTS/name),label=name,interactive=False)
    with gr.Tab('07 · Nasıl çalışır?'):
        gr.HTML(diagram())
        gr.Markdown('''## Araştırma amacı
Görüntü kalitesi ile tanıma güvenilirliği arasındaki ilişkiyi incelemek. Görsel kalite artışı tek başına tanıma başarısı anlamına gelmez.

### 1. Görüntü kalitesi (IQA)
Kontrast piksel standart sapmasıdır. Keskinlik Laplacian varyansı ile ölçülür; gürültü de bu değeri artırabilir. Gürültü göstergesi medyan filtre artıklarının mutlak medyanıdır. Parlaklık ortalama piksel değeridir. Bunlar referanssız vekil ölçütlerdir; BRISQUE değildir.

### 2. Önerilen ön işleme
CLAHE yerel kontrastı düzenler; medyan filtre gürültüyü azaltabilir. Morfolojik işlemler görüntü yapısını değiştirebilir. Bu panel bu işlemleri çalıştırmaz; arşiv kalite sonuçlarını gösterir.

### 3. CRNN-CTC (önerilen mimari)
CNN görsel özellikleri çıkarır, tekrarlayan ağ dizisel bağlamı temsil eder, CTC ise hizalama gerektirmeden dizileri modeller. Model Laboratuvarı sekmesi mevcut model ağırlıklarıyla canlı tanıma ve belirsizlik analizi yapar.

### 4. Güvenilirlik
Güven, tahmin olasılığına ilişkin bir ölçümdür. Shannon entropisi dağılım belirsizliğini ölçer. Pearson ve Spearman korelasyonları hata ile ilişkiyi inceler. ROC-AUC hata sıralamasını, ECE ve MCE kalibrasyon farklarını, Brier ve NLL olasılık tahminlerini değerlendirir.

### 5. Deney tasarımı ve sınırlamalar
Kullanıcının düzelttiği eğitim bölümü %70/%15/%15 olarak bildirilmiştir; bu panel eğitim kodunu değiştirmez. Arşiv kalite ve OCR deneyleri farklı veri kümelerindedir. Önce/sonra OCR ölçümleri değişmemiştir. BRISQUE uygulanmamıştır. Ablasyon sonuçları mevcut CSV dosyalarından okunur; panel yeni toplu deney sonucu üretmez.
''')

if __name__=='__main__':
    demo.launch(theme=gr.themes.Soft(primary_hue='cyan'),css=CSS,server_name='127.0.0.1')
