function w = trap_weights(x)
% Trapezoidal quadrature weights for continuous-grid calculations
% Mostly used in the marginal recovery stage, but conceptually part of
% numerical integration infrastructure

x = x(:);
n = numel(x);

if n < 2, error('Need at least 2 grid points'); end
if any(diff(x) <= 0), error('x must be strictly increasing'); end

w = zeros(n,1);
dx = diff(x);
w(1) = dx(1)/2;
w(end) = dx(end)/2;

for i = 2:n-1
    w(i) = (dx(i-1) + dx(i))/2;
end
end
