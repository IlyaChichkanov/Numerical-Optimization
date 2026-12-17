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
