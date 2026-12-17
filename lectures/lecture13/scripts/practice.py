import casadi as ca

def controller(N, weight=1., limit=2.):
    """Собираем задачу один раз. Параметры обновляем при каждом измерении."""
    opt = ca.Opti()
    v = opt.variable(N+1)
    u = opt.variable(N)
    measured = opt.parameter()
    target = opt.parameter(N)
    opt.subject_to(v[0] == measured)
    opt.subject_to(v[1:] == v[:-1] + u)
    opt.subject_to(opt.bounded(-limit, u, limit))
    opt.minimize(.5*(ca.sumsqr(v[1:]-target) + weight*ca.sumsqr(u)))
    opt.solver('ipopt', {'print_time':False},
               {'print_level':0,'sb':'yes','tol':1e-13,'acceptable_iter':0,'bound_relax_factor':0.})
    def solve(speed, reference):
        opt.set_value(measured, speed)
        opt.set_value(target, reference)
        result = opt.solve()
        return np.atleast_1d(result.value(u)), np.atleast_1d(result.value(v))
    return solve
def drive(N, weight=1., limit=2., shock=0.):
    solve = controller(N, weight, limit)
    speeds, commands = [6.], []
    for k in range(7):
        times = np.arange(k+1,k+N+1)
        reference = np.where(times<4,6.,2.)
        actions, forecast = solve(speeds[-1],reference)
        command = actions[0]
        disturbance = shock if k+1==3 else 0.
        speeds.append(speeds[-1]+command+disturbance)
        commands.append(command)
        assert np.max(np.abs(np.diff(forecast)-actions)) < 1e-6
        assert np.max(np.abs(actions)) <= limit+1e-6
    return np.array(speeds), np.array(commands)

for n in (1,2,4):
    speeds, commands = drive(n)
    print(f'N={n}, скорость в 4 с {speeds[4]:.3f}, команды',commands.round(3))
    plt.plot(speeds,'o-',label=f'N={n}')
plt.step(range(8),[6]*4+[2]*4,where='post',ls=':',label='Цель')
plt.xlabel('Время, с')
plt.ylabel('Скорость, м/с')
plt.legend()
plt.show()
