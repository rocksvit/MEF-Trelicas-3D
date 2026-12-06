import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from solver import solve
st.set_page_config(page_title='MEF – Treliças 3D',layout='wide')
st.title('MEF – Treliças 3D')
st.caption('Método da rigidez direta • análise elástica linear • unidades SI: m, N, Pa')
st.info('Exemplo inicial: três barras ligando um nó superior a três nós fixos. Edite as tabelas e clique em Calcular.')
with st.sidebar:
    st.header('Modelo')
    scale=st.slider('Amplificação da deformada',1,1000,100)
    st.markdown('**Hipóteses:** barras articuladas, esforços exclusivamente axiais, pequenas deformações, material elástico linear. Sem peso próprio automático, flambagem ou dimensionamento.')
    st.markdown('Numeração dos nós: ordem das linhas, começando em 1. Apoios marcados impedem o deslocamento na direção indicada.')
cols=['X','Y','Z','Fx','Fy','Fz','Fixar X','Fixar Y','Fixar Z']
base=pd.DataFrame([[0,0,0,0,0,0,True,True,True],[4,0,0,0,0,0,True,True,True],[2,3,0,0,0,0,True,True,True],[2,1,3,0,0,-10000,False,False,False]],columns=cols)
for c in cols[:6]: base[c]=base[c].astype(float)
st.subheader('1. Nós, forças e apoios')
nodes=st.data_editor(base,num_rows='dynamic',key='nodes',use_container_width=True)
st.subheader('2. Barras e propriedades')
bars=st.data_editor(pd.DataFrame({'Nó i':[1,2,3],'Nó j':[4,4,4],'E (Pa)':[200e9]*3,'A (m²)':[0.001]*3}),num_rows='dynamic',key='bars',use_container_width=True)
if st.button('Calcular',type='primary'): st.session_state['run']=True
if st.session_state.get('run'):
    try:
        if nodes.isna().any().any() or bars.isna().any().any() or len(nodes)==0 or len(bars)==0: raise ValueError('Preencha todas as células e inclua nós e barras.')
        p=nodes[cols[:3]].to_numpy(float); f=nodes[cols[3:6]].to_numpy(float); fixed=nodes[cols[6:]].to_numpy(bool)
        b=bars.to_numpy(float)
        if not np.equal(b[:,:2],np.floor(b[:,:2])).all(): raise ValueError('Os números dos nós devem ser inteiros.')
        u,r,K,res=solve(p,b,f,fixed)
        st.success('Cálculo concluído.')
        c1,c2,c3=st.columns(3); c1.metric('Nós',len(p)); c2.metric('Barras',len(b)); c3.metric('Deslocamento máximo',f'{np.linalg.norm(u,axis=1).max()*1000:.4f} mm')
        fig=go.Figure(); pdform=p+scale*u
        for idx,(i,j,E,A) in enumerate(b):
            ix=[int(i)-1,int(j)-1]; N=res[idx][3]; color='#2563eb' if N>1e-7 else '#dc2626' if N< -1e-7 else '#888888'
            fig.add_trace(go.Scatter3d(x=p[ix,0],y=p[ix,1],z=p[ix,2],mode='lines',line=dict(color='gray',dash='dash',width=4),showlegend=False,hoverinfo='skip'))
            fig.add_trace(go.Scatter3d(x=pdform[ix,0],y=pdform[ix,1],z=pdform[ix,2],mode='lines',line=dict(color=color,width=7),name=f'Barra {idx+1}: {N/1000:.3f} kN',showlegend=False))
        fig.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='markers+text',text=[str(i+1) for i in range(len(p))],marker=dict(size=5,color=['black' if x.any() else 'gray' for x in fixed]),name='Nós originais'))
        fig.update_layout(scene=dict(aspectmode='data',xaxis_title='X (m)',yaxis_title='Y (m)',zaxis_title='Z (m)'),height=550,margin=dict(l=0,r=0,t=0,b=0))
        st.subheader('3. Visualização'); st.caption('Cinza tracejado: original | Azul: tração | Vermelho: compressão | Cinza sólido: esforço nulo. Nós pretos: apoio.')
        st.plotly_chart(fig,use_container_width=True)
        nd=pd.DataFrame(np.c_[u*1000,r/1000],columns=['Ux (mm)','Uy (mm)','Uz (mm)','Rx (kN)','Ry (kN)','Rz (kN)'],index=np.arange(1,len(p)+1)); nd.index.name='Nó'
        bd=pd.DataFrame([[L,e,s/1e6,N/1000,'Tração' if N>1e-7 else 'Compressão' if N< -1e-7 else 'Nulo'] for L,e,s,N,k in res],columns=['L (m)','Deformação','Tensão (MPa)','Normal (kN)','Estado'],index=np.arange(1,len(b)+1)); bd.index.name='Barra'
        st.subheader('4. Resultados'); st.dataframe(nd); st.dataframe(bd)
        st.download_button('Baixar resultados nodais CSV',nd.to_csv(sep=';',decimal=',').encode('utf-8-sig'),'nos.csv'); st.download_button('Baixar resultados das barras CSV',bd.to_csv(sep=';',decimal=',').encode('utf-8-sig'),'barras.csv')
        with st.expander('Matrizes de rigidez (N/m)'):
            labels=[f'{i+1}{a}' for i in range(len(p)) for a in 'xyz']; st.write('Matriz global'); st.dataframe(pd.DataFrame(K,index=labels,columns=labels)); st.download_button('Baixar matriz global',pd.DataFrame(K,index=labels,columns=labels).to_csv().encode(),'K.csv')
            idx=st.selectbox('Matriz da barra',range(1,len(b)+1)); st.dataframe(pd.DataFrame(res[idx-1][4]))
        st.caption(f'Resíduo máximo nos graus livres: {np.max(np.abs(r[~fixed]),initial=0):.3e} N. Equilíbrio global de forças: {np.linalg.norm((r+f).sum(axis=0)):.3e} N.')
    except (ValueError,TypeError,np.linalg.LinAlgError,OverflowError) as e: st.error(str(e))
