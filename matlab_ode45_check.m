% Same equation solved with MATLAB's ode45: tau*y' + y = f(t), y(0) = 0
tau = 2/8000;  A = 0.15;  w = 2*pi*2000;  a = w*tau;
[t, y] = ode45(@(t, y) (A*cos(w*t) - y)/tau, [0 12*tau], 0);
exact = A/(1 + a^2) * (cos(w*t) + a*sin(w*t) - exp(-t/tau));
fprintf('ode45: %d points, maximum error %.2e\n', numel(t), max(abs(y - exact)));
plot(t*1000, exact, 'k-', t*1000, y, 'bo');
xlabel('Time (ms)');  ylabel('Output y');  legend('Exact', 'ode45');
