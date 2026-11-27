import html
import json
import numpy as np
import pandas as pd
import joblib
import streamlit as st
from preparar_dados import DATA, OUT, MODELS, GRAPH
from otimizar import predict_bundle

st.set_page_config(page_title='Imóvel RS | Inteligência imobiliária', page_icon='🏙️', layout='wide')
st.markdown('''<style>
.block-container {max-width: 1250px; padding-top: 2rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] {background:#0E1522;}
[data-testid="stSidebar"] * {color:#F7FAFF !important;}
[data-testid="stSidebar"] [role="radiogroup"] {gap:12px;}
.hero {background:linear-gradient(115deg,#0E1522,#18263A);padding:32px 36px;border-left:5px solid #2965F5;border-radius:12px;color:#fff;margin-bottom:24px;}
.hero h1 {color:white;font-size:36px;margin:8px 0;letter-spacing:-1px;}
.hero p {color:#DEE6F2;margin:0;font-size:15px;}
.eyebrow {color:#20C9C5;font-size:12px;font-weight:700;letter-spacing:2px;}
.result {background:#0E1522;border-radius:12px;border-left:4px solid #20C9C5;padding:26px;color:white;min-height:150px;}
.result small {color:#9BAABC;} .result h2 {color:#B6F32D;font-size:32px;margin:12px 0;}
[data-testid="stMetric"] {background:#fff;border:1px solid #D8E0EC;border-radius:12px;padding:16px;}
[data-testid="stMetricValue"] {font-size:26px;}
.stButton button[kind="primary"] {background:#2965F5;border-color:#2965F5;color:white;}
.stButton button {border-radius:9px;min-height:46px;font-weight:600;}
</style>''', unsafe_allow_html=True)

def money(v):
    return 'R$ '+f'{v:,.2f}'.replace(',','_').replace('.',',').replace('_','.')
def decimal(v,n=2): return f'{v:.{n}f}'.replace('.',',')
def hero(kicker,title,desc):
    st.markdown(f'<div class="hero"><div class="eyebrow">{kicker}</div><h1>{title}</h1><p>{desc}</p></div>',unsafe_allow_html=True)

@st.cache_resource
def load_model(stamp): return joblib.load(MODELS/'rna_v2.joblib')
@st.cache_data
def load_data(stamp): return pd.read_csv(DATA/'imoveis_v2.csv',dtype={'cep3':str,'cep5':str,'cep8':str})
def read_json(name):
    p=OUT/name
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None

def show_table(name):
    p=OUT/name
    if p.exists(): st.dataframe(pd.read_csv(p),hide_index=True,use_container_width=True)
    else: st.info('Relatório ainda não disponível. Execute o treinamento.')

with st.sidebar:
    st.markdown('## IMÓVEL RS')
    st.caption('INTELIGÊNCIA IMOBILIÁRIA')
    st.markdown('---')
    page=st.radio('Navegação',['Estimativa de valor','Desempenho do modelo','Base de dados','Sobre o projeto'],label_visibility='collapsed')
    st.markdown('---')
    st.caption('PORTO ALEGRE · RS\n\nITBI 2025–2026\n\nProjeto acadêmico de inteligência artificial')

r=read_json('teste_v2.json')
audit=read_json('auditoria.json')
if page=='Estimativa de valor':
    hero('AVALIAÇÃO IMOBILIÁRIA • RNA','Estime o valor de um imóvel','Informe as características de uma casa ou apartamento em Porto Alegre.')
    mp=MODELS/'rna_v2.joblib'; dp=DATA/'imoveis_v2.csv'
    if not mp.exists() or not dp.exists():
        st.warning('O modelo ou a base processada não está disponível neste computador.')
        st.markdown('Baixe os arquivos oficiais do ITBI para `dados/brutos` e execute:')
        st.code('py otimizar.py --modo completo',language='powershell'); st.stop()
    b=load_model(mp.stat().st_mtime); d=load_data(dp.stat().st_mtime)
    q=d[d.split.eq('treino')].copy()
    left,right=st.columns([1.45,1],gap='large')
    with left:
        with st.container(border=True):
            st.subheader('01 / Localização')
            tipo=st.radio('Tipo de imóvel', sorted(q.tipo.dropna().unique()),horizontal=True)
            q=q[q.tipo.eq(tipo)]
            bairro=st.selectbox('Bairro',sorted(q.bairro.dropna().unique()))
            q=q[q.bairro.eq(bairro)]
            rua=st.selectbox('Logradouro',sorted(q.rua.dropna().unique()))
            q=q[q.rua.eq(rua)]
            cep=st.selectbox('CEP',sorted(q.cep8.dropna().unique()))
            q=q[q.cep8.eq(cep)]
            subtipo=st.selectbox('Categoria residencial',sorted(q.subtipo.dropna().unique()))
            q=q[q.subtipo.eq(subtipo)]
        with st.container(border=True):
            st.subheader('02 / Características')
            c1,c2=st.columns(2)
            a=c1.number_input('Área privativa (m²)',min_value=1.,value=80.,step=5.)
            t=c2.number_input('Área construída total (m²)',min_value=1.,value=100.,step=5.)
            l=st.number_input('Área do terreno (m²)',min_value=0.,value=200. if tipo=='Casa' else 0.,step=10.,key='terreno_'+tipo)
            unknown=st.checkbox('Não sei a idade do imóvel')
            idade=np.nan if unknown else st.number_input('Idade do imóvel (anos)',min_value=0,max_value=200,value=15)
        run=st.button('Calcular estimativa',type='primary',use_container_width=True)
    with right:
        st.subheader('Resultado da avaliação')
        if run and t<a:
            st.error('A área construída total deve ser maior ou igual à privativa.')
        elif run:
            x=pd.DataFrame([dict(tipo=tipo,bairro=bairro,cep3=cep[:3],cep5=cep[:5],cep8=cep,rua=rua,subtipo=subtipo,area_privativa=a,area_total=t,area_terreno=l,idade=idade)])
            p=float(predict_bundle(b,x)[0])
            if not np.isfinite(p) or p<=0: st.error('Não foi possível obter uma estimativa válida.')
            else:
                st.markdown(f'<div class="result"><small>VALOR FISCAL ESTIMADO</small><h2>{money(p)}</h2><small>Estimativa calculada pela rede neural</small></div>',unsafe_allow_html=True)
                st.metric('Valor estimado por m² privativo',money(p/a))
                st.metric('Registros históricos nesta combinação',len(q))
                st.caption(f'{tipo} · {bairro} · {a:g} m² privativos')
                if len(q)<5 or any(x[k].iloc[0]<q[k].min() or x[k].iloc[0]>q[k].max() for k in ['area_privativa','area_total','area_terreno']): st.warning('Poucos exemplos comparáveis ou áreas fora da faixa histórica. Interprete com cautela.')
        else:
            st.markdown('<div class="result"><small>VALOR FISCAL ESTIMADO</small><h2>R$ —</h2><small>Preencha os dados e calcule a estimativa.</small></div>',unsafe_allow_html=True)
        st.info('O resultado estima a base de cálculo do ITBI, não o preço efetivo de venda. Não substitui avaliação profissional.')
        if r:
            st.caption('Desempenho histórico do modelo em teste retrospectivo')
            c1,c2=st.columns(2); c1.metric('R²',decimal(r['R2'],4)); c2.metric('MAPE',decimal(r['MAPE'])+'%')
elif page=='Desempenho do modelo':
    hero('ANÁLISE EXPERIMENTAL','Desempenho da rede neural','Métricas, experimentos e diagnóstico dos erros de previsão.')
    if r:
        cols=st.columns(4)
        for c,label,v in zip(cols,['R²','MAPE','MAE','RMSE'],[decimal(r['R2'],4),decimal(r['MAPE'])+'%',money(r['MAE']),money(r['RMSE'])]): c.metric(label,v)
        st.caption('Teste retrospectivo de 2026 • '+r['modelo']+' • R² não equivale à acurácia.')
    else: st.info('Treine o modelo para gerar as métricas.')
    st.subheader('Comparação das arquiteturas na validação')
    show_table('validacao_v2.csv')
    c1,c2=st.columns(2)
    for c,name,title in [(c1,'comparacao_v2.png','Erro por arquitetura'),(c2,'real_previsto_v2.png','Valores reais × previstos')]:
        with c:
            st.markdown('**'+title+'**')
            if (GRAPH/name).exists(): st.image(str(GRAPH/name),use_container_width=True)
    st.subheader('Diagnóstico dos erros')
    tabs=st.tabs(['Tipo de imóvel','Bairro','Faixa de valor'])
    for tab,k in zip(tabs,['tipo','bairro','faixa']):
        with tab: show_table(f'erros_v2_{k}.csv')
elif page=='Base de dados':
    hero('DADOS REAIS • 2025–2026','Qualidade e cobertura','Dados oficiais do ITBI da Prefeitura de Porto Alegre.')
    if audit:
        parts=audit.get('particoes',{}); cols=st.columns(3)
        cols[0].metric('Registros originais',f"{audit['originais']:,}".replace(',','.')); cols[1].metric('Registros utilizados',f'{sum(parts.values()):,}'.replace(',','.')); cols[2].metric('Bairros',audit.get('bairros','—'))
        st.subheader('Divisão cronológica'); st.bar_chart(pd.Series(parts,name='Registros'))
        st.subheader('Tipos de imóvel'); st.bar_chart(pd.Series(audit.get('tipos',{}),name='Registros'))
        with st.expander('Auditoria completa'): st.json(audit)
    st.markdown('[Fonte oficial dos dados](https://dadosabertos.poa.br/dataset/itbi)')
else:
    hero('PROJETO ACADÊMICO','Inteligência artificial aplicada','Estimativa de valores imobiliários com aprendizagem supervisionada.')
    st.markdown('### Metodologia\nA aplicação utiliza redes MLP do Scikit-learn, atributos derivados das áreas e referências históricas de localização. O modelo selecionado combina uma rede geral e especialistas por tipo de imóvel, quando disponíveis.\n\n### Limitações\nA base não inclui características como acabamento, conservação ou quantidade de quartos. O modelo foi avaliado retrospectivamente e não substitui uma avaliação imobiliária.\n\n### Tecnologias\nPython · Pandas · NumPy · Scikit-learn · Streamlit')
