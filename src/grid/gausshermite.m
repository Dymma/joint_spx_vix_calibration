function [x, w] = gausshermite(n)
% Quadrature nodes and weights for Gaussian Integration
% Used for S_1 and V

    beta = sqrt((1:n-1) / 2);
    J = diag(beta, 1) + diag(beta, -1);
    [V, D] = eig(J);
    x = diag(D);
    [x, idx] = sort(x);
    w = sqrt(pi) * V(1, idx)'.^2;
    x = x(:);
    w = w(:);
end