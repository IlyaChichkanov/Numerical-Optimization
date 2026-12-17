"""Движение по дуге. Учебная кинематическая модель, без динамики шин."""
import numpy as np
import casadi as ca
import matplotlib.pyplot as plt

dt, N, L = .2, 10, 2.7
radius, speed = 16., 5.

def reference(indices):
    angle = speed*dt*np.asarray(indices)/radius
    return np.vstack([radius*np.sin(angle), radius*(1-np.cos(angle)),
                      angle, speed*np.ones_like(angle)])

def bicycle(state, command, length, math):
    x,y,theta,v = [state[i] for i in range(4)]
    a,delta = command[0],command[1]
    return [x+dt*v*math.cos(theta), y+dt*v*math.sin(theta),
            theta+dt*v*math.tan(delta)/length, v+dt*a]

def steering_problem():
    opt = ca.Opti()
    X,U = opt.variable(4,N+1),opt.variable(2,N)
    now,R = opt.parameter(4),opt.parameter(4,N)
    opt.subject_to(X[:,0]==now)
    for j in range(N):
        step = bicycle(X[:,j],U[:,j],L,ca)
        opt.subject_to(X[:,j+1]==ca.vertcat(*step))
    opt.subject_to(opt.bounded(-2,U[0,:],2))
    opt.subject_to(opt.bounded(-.35,U[1,:],.35))
    opt.subject_to(opt.bounded(0,X[3,:],8))
    E = X[:,1:]-R
    opt.minimize(ca.sumsqr(E[:2,:])+2*ca.sumsqr(E[2,:])+ca.sumsqr(E[3,:])
                 +.1*ca.sumsqr(U[0,:])+.5*ca.sumsqr(U[1,:]))
    opt.solver('ipopt',{'print_time':False},{'print_level':0,'sb':'yes','tol':1e-8})
    def solve(x,r):
        opt.set_value(now,x)
        opt.set_value(R,r)
        opt.set_initial(X,np.column_stack([x,r]))
        sol=opt.solve()
        return sol.value(X),sol.value(U)
    return solve

def experiment(solve, actual_length):
    path=[np.array([0.,-1.,0.,5.])]
    forecasts,commands=[],[]
    for k in range(26):
        X,U=solve(path[-1],reference(np.arange(k+1,k+N+1)))
        assert np.max(abs(U[0]))<=2.00001 and np.max(abs(U[1]))<=.35001
        expected=np.array(bicycle(X[:,:-1],U,L,np))
        np.testing.assert_allclose(X[:,1:],expected,atol=1e-6)
        forecasts.append(X)
        commands.append(U[:,0])
        path.append(np.array(bicycle(path[-1],U[:,0],actual_length,np)))
    return np.array(path).T, np.array(commands).T, forecasts

def show_nmpc():
    solve=steering_problem()
    nominal,_,_=experiment(solve,L)
    path,commands,plans=experiment(solve,3.3)
    target=reference(np.arange(27))
    fig,(a,b)=plt.subplots(1,2,figsize=(10,4.6),layout='constrained')
    a.plot(*target[:2],ls='--',color='#374759',label='Заданная дуга')
    a.plot(*path[:2],color='#116a88',label='Движение при L = 3,3 м')
    k=4
    a.plot(*plans[k][:2],':o',color='#cf511e',ms=3,label='Прогноз из точки A')
    a.scatter(*path[:2,k],color='#cf511e',s=50,zorder=4)
    a.annotate('A',path[:2,k],xytext=(-3,10),textcoords='offset points')
    a.set(aspect='equal',xlabel='X, м',ylabel='Y, м')
    a.legend(fontsize=8,loc='upper left')
    for data,color,label in [(nominal,'#c25128','Модель точна'),(path,'#116a88','База длиннее на 0,6 м')]:
        errors=np.linalg.norm(data[:2]-target[:2],axis=0)
        b.plot(dt*np.arange(27),errors,color=color,label=label)
        print(label,'— ошибка положения в конце, м:',round(errors[-1],3))
    b.set(xlabel='Время, с',ylabel='Ошибка положения, м')
    b.legend(fontsize=9)
    b.grid(alpha=.2)
    return fig

if __name__=='__main__':
    from pathlib import Path
    show_nmpc().savefig(Path(__file__).resolve().parents[1]/'img/08_nmpc.png',dpi=135)
