function [x, w] = gausslegendre(n)
%  Quadrature nodes and weights for Gaussian integration
%  Used for the conditional lognormal kernel through Z
%
%   Inputs:
%       n  - quadrature nodes
%
%   Outputs:
%       x  - n x 1 vector of nodes in [-1,1]
%       w  - n x 1 vector of weights

    beta = (1:n-1) ./ sqrt(4*(1:n-1).^2 - 1);
    J = diag(beta, 1) + diag(beta, -1);
    [V, D] = eig(J);
    x = diag(D);
    [x, idx] = sort(x);
    w = 2 * V(1, idx)'.^2;
    x = x(:);
    w = w(:);
end