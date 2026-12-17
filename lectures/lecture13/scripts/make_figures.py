import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

def plan(v, target, limit=2., weight=1.):
    """Скорость сейчас, задания на следующие N секунд, предел |u| и вес усилия."""
    r = np.atleast_1d(np.asarray(target, dtype=float))
    n = len(r)
    S = np.tril(np.ones((n, n)))
    H = S.T @ S + weight*np.eye(n)
    c = S.T @ (v-r)
    result = minimize(lambda u: .5*u@H@u + c@u, np.zeros(n),
                      jac=lambda u: H@u + c, bounds=[(-limit,limit)]*n,
                      method='SLSQP', options={'ftol':1e-12, 'maxiter':200})
    if not result.success:
        raise RuntimeError(result.message)
    u = result.x
    # Для границ на каждую команду условие ККТ равносильно этой проверке.
    residual = u - np.clip(u-(H@u+c), -limit, limit)
    assert np.max(np.abs(residual)) < 2e-5
    return u, v+S@u
def simulate(horizon=2, disturbance=-2., feedback=True, weight=1.):
    # Первые 6 секунд держим 6 м/с. В момент 3 с скорость меняется скачком.
    speed, commands = [6.], []
    fixed, _ = plan(6., [6.]*6, weight=weight)
    for k in range(6):
        if feedback:
            u, _ = plan(speed[-1], [6.]*horizon, weight=weight)
            command = u[0]
        else:
            command = fixed[k]
        commands.append(command)
        speed.append(speed[-1]+command+(disturbance if k+1==3 else 0.))
    return np.array(speed), np.array(commands)
def preview(horizon):
    # В момент 4 с желаемая скорость снижается с 6 до 2 м/с.
    speed, commands = [6.], []
    for k in range(7):
        times = np.arange(k+1, k+horizon+1)
        target = np.where(times < 4, 6., 2.)
        u, _ = plan(speed[-1], target)
        commands.append(u[0])
        speed.append(speed[-1]+u[0])
    return np.array(speed), np.array(commands)
def two_steps():
    u, v = plan(4., [6.,6.])
    next_u, next_v = plan(v[0], [6.,6.])
    fig,ax = plt.subplots(figsize=(8,3.8),layout='constrained')
    ax.axhline(6,color='#657280',ls=':',label='Цель')
    ax.plot([0,1,2],[4.,*v],'o--',color='#b65227',lw=2,label='План в момент 0')
    ax.plot([1,2,3],[v[0],*next_v],'o-',color='#146995',lw=2,label='План в момент 1')
    for x,y,dy in [(0,4.,10),(1,v[0],10),(2,v[1],-20),(2,next_v[0],10),(3,next_v[1],-20)]:
        ax.annotate(f'{y:.2f}',(x,y),xytext=(0,dy),textcoords='offset points',ha='center')
    ax.set(xticks=range(4),ylim=(3.9,6.25),xlabel='Время, с',ylabel='Скорость, м/с')
    ax.legend(loc='lower right')
    return fig
def policy():
    e = np.linspace(-6,6,121)
    actions = [plan(6.-d,[6.,6.])[0][0] for d in e]
    np.testing.assert_allclose(actions,np.clip(.6*e,-2,2),atol=2e-6)
    fig,ax = plt.subplots(figsize=(8,3.8),layout='constrained')
    ax.plot(e,.6*e,'--',color='#8c909b',label='Без ограничения')
    ax.plot(e,actions,color='#146995',lw=3,label='Решение QP')
    for d in [-10/3,10/3]:
        ax.axvline(d,ls=':',color='#b65227')
    ax.set(xlabel='Ошибка e = 6 − v, м/с',ylabel='Первая команда, м/с²',
           xticks=[-6,-10/3,0,10/3,6],xticklabels=['−6','−10/3','0','10/3','6'])
    ax.legend()
    return fig
def compare(mode):
    fig,(a,b) = plt.subplots(2,1,figsize=(8.5,5.4),sharex=True,layout='constrained')
    if mode=='shock':
        cases = [('Исходный план',simulate(feedback=False)),('MPC',simulate())]
        a.axhline(6,ls=':',color='gray',label='Цель')
        a.axvline(3,ls=':',color='gray')
    else:
        cases = [('Один шаг',preview(1)),('Два шага',preview(2))]
        a.step(range(8),[6]*4+[2]*4,where='post',ls=':',color='gray',label='Цель')
    for (name,(y,u)),color,marker in zip(cases,['#b65227','#146995'],['s','o']):
        a.plot(range(len(y)),y,marker+'-',lw=2,color=color,label=name,ms=5)
        b.stairs(u,range(len(y)),baseline=None,color=color,lw=2)
    a.set_ylabel('Скорость, м/с')
    a.legend(ncol=3,fontsize=9,loc='lower left' if mode=='preview' else 'center left')
    b.set(xlabel='Время, с',ylabel='Ускорение, м/с²',xticks=range(len(y)),ylim=(-2.2,2.2))
    for ax in (a,b):
        ax.grid(alpha=.2)
    return fig
np.testing.assert_allclose(plan(4,[6,6])[0],[1.2,.4],atol=1e-6)
np.testing.assert_allclose(plan(2,[6,6])[0],[2.,1.],atol=1e-6)
np.testing.assert_allclose(plan(6,[6,2])[0],[-.8,-1.6],atol=1e-6)
np.testing.assert_allclose(simulate()[0],[6,6,6,4,5.2,5.68,5.872],atol=1e-6)
np.testing.assert_allclose(simulate(disturbance=0)[0],6,atol=1e-6)
for n in [1,2,4]:
    print(n, preview(n))
from pathlib import Path
out = Path(__file__).resolve().parents[1]/'img'
out.mkdir(exist_ok=True)
for name,fig in [('01_shift',two_steps()),('02_policy',policy()),('03_feedback',compare('shock')),('04_preview',compare('preview'))]:
    fig.savefig(out/(name+'.png'),dpi=135)
    plt.close(fig)

def structure(n=12):
    S = np.tril(np.ones((n,n)))
    D = np.eye(n)-np.eye(n,k=-1)
    J = np.hstack((D,-np.eye(n)))
    fig,(a,b)=plt.subplots(1,2,figsize=(9,3.8),width_ratios=[1,2],layout='constrained')
    for ax,M,title in [(a,S,'Прогноз скоростей'),(b,J,'Уравнения движения')]:
        ax.spy(M,markersize=7,color='#146995')
        ax.set_title(title,pad=12)
        ax.set_xticks([])
        ax.set_yticks([0,n-1],labels=['1',str(n)])
    b.axvline(n-.5,c='#b65227',ls='--')
    a.set_xlabel('Команды')
    b.set_xlabel('Скорости                         Команды')
    return fig

structure().savefig(out/'05_structure.png',dpi=135)
plt.close('all')

from PIL import Image
from io import BytesIO

def timeline():
    frames=[]
    for k in range(6):
        fig,a=plt.subplots(figsize=(7.8,3.25),layout='constrained')
        y,_=preview(2)
        r=np.where(np.arange(k+1,k+3)<4,6.,2.)
        u,v=plan(y[k],r)
        a.axvspan(k,k+2,color='#d4eafa')
        a.step(range(8),[6]*4+[2]*4,where='post',color='#667582',ls=':',label='Цель')
        a.plot(range(k+1),y[:k+1],'o-',color='#146995',lw=2,label='Измерения')
        a.plot(range(k,k+3),[y[k],*v],'o--',color='#b65227',lw=2,label='Прогноз')
        a.axvline(k,color='#146995',ls=':')
        a.set(xlim=(-.2,7.2),ylim=(.3,6.6),xticks=range(8),xlabel='Время, с',ylabel='Скорость, м/с',
              title=f'Сейчас {k} с. Горизонт до {k+2} с. Первая команда {u[0]:+.2f} м/с²')
        a.legend(loc='lower left',ncol=3,fontsize=9)
        buf=BytesIO()
        fig.savefig(buf,format='png',facecolor='white')
        frames.append(Image.open(buf).convert('RGB').convert('P',palette=Image.Palette.ADAPTIVE))
        plt.close(fig)
    frames[0].save(out/'06_horizon.gif',save_all=True,append_images=frames[1:],duration=1900,loop=0)
timeline()

def weights():
    fig,(a,b)=plt.subplots(1,2,figsize=(9,3.4),layout='constrained')
    for w,c in zip([.25,1.,4.],['#bd501d','#096d85','#7154a4']):
        u,v=plan(4,[6.,6.],weight=w)
        a.plot([0,1,2],[4,*v],'o-',color=c,label=f'w = {w:g}')
        b.stairs(u,[0,1,2],baseline=None,color=c,lw=2)
    a.axhline(6,color='0.4',ls='--')
    a.legend()
    a.set_ylabel('Скорость, м/с')
    b.set_ylabel('Ускорение, м/с²')
    for ax in (a,b):
        ax.set(xticks=[0,1,2],xlabel='Время, с')
        ax.grid(alpha=.2)
    return fig

weights().savefig(out/'07_weights.png',dpi=135)

from matplotlib.patches import Arc
fig,ax=plt.subplots(figsize=(7,3),layout='constrained')
ax.set(aspect='equal',xlim=(-.55,5),ylim=(-.58,2.4))
ax.axis('off')
def ray(p,t,length,**kwargs):
    q=p+length*np.array([np.cos(t),np.sin(t)])
    ax.plot(*np.array([p,q]).T,**kwargs)
    return q
p=np.zeros(2)
t=.38
q=ray(p,t,3,color='#116a88',lw=3)
for pos,angle in [(p,t),(q,t+.56)]:
    ray(pos,t,1.55,color='0.5',ls='--')
    for sign in (-1,1):
        ray(pos,angle,.42*sign,color='#233747',lw=9,solid_capstyle='round')
for pos,start,end,name,offset in [(p,0,t,'θ',(1.13,.14)),(q,t,t+.56,'δ',(.86,.64))]:
    ax.add_patch(Arc(pos,1.85,1.85,theta1=np.degrees(start),theta2=np.degrees(end),color='#bb471a',lw=2))
    ax.text(*(pos+offset),name,color='#bb471a',fontsize=15)
for v,label in [((4.7,0),'X'),((0,2.1),'Y')]:
    ax.annotate('',v,p,arrowprops=dict(arrowstyle='->',color='0.35'))
    ax.text(*v,label)
ax.text(1.34,.78,'L',fontsize=14,color='#116a88')
ax.text(-.4,-.49,'Задняя ось (X, Y)')
ax.text(1.18,2,'Переднее колесо')
fig.savefig(out/'09_bicycle.png',dpi=135)

fig,ax=plt.subplots(figsize=(9,2.45),layout='constrained')
ax.set(xlim=(0,10),ylim=(0,3))
ax.axis('off')
for x,y,s in [(1.2,2,'Желаемая скорость'),(4.5,2,'Регулятор'),(8.4,2,'Автомобиль'),(8.4,.48,'Датчик скорости')]:
    ax.text(x,y,s,ha='center',va='center',bbox=dict(boxstyle='round,pad=.5',fc='#e8f4f7',ec='#116a88'))
for start,end in [((2.55,2),(3.68,2)),((5.32,2),(7.43,2)),((8.4,1.67),(8.4,.81)),((7.2,.48),(4.5,1.67))]:
    ax.annotate('',end,start,arrowprops=dict(arrowstyle='->',lw=1.5,connectionstyle='angle,angleA=180,angleB=90' if start[0]==7.2 else 'arc3'))
ax.text(6.38,2.22,'Ускорение',ha='center')
ax.text(5.85,.68,'Измеренная скорость',ha='center')
fig.savefig(out/'10_feedback.png',dpi=135)
plt.close('all')
