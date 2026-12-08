function val = fitted_forward_log_contract_gap(xgrid_1, q_1, xgrid_2, q_2, F12, delta, xfloor)
%FITTED_FORWARD_LOG_CONTRACT_GAP  E2[L(S2)] - E1[L(F12*S1)] from fitted densities.
%   L(x) = -(2/delta) log(x). Returns the SPX side of the eq-(39)/(4.2) finite
%   consistency condition, i.e. (-2/delta)*( E[log S2] - E[log S1] - log F12 ).
%
%   xfloor (optional, default 0): lower price floor for the log-contract
%   integration. For a proper density log(s)*q(s) -> 0 as s -> 0, but on a grid
%   whose first node sits at s = 0 the term is evaluated as log(realmin)*q(0) ~
%   -708*q(0), which fabricates enormous spurious variance even when q(0) is
%   numerically negligible. We therefore zero the log-contract integrand on
%   nodes with x <= xfloor (taking the correct s->0 limit of 0). The default
%   xfloor = 0 removes ONLY the singular s = 0 node and changes nothing
%   legitimate; pass a small positive fraction of the forward (e.g. 1e-3*F) to
%   also clear any near-zero nodes carrying meaningless mass.

    if nargin < 7 || isempty(xfloor), xfloor = 0; end
    if delta <= 0
        error('Delta must be positive in fitted_forward_log_contract_gap.');
    end

    xgrid_1 = xgrid_1(:);
    q_1 = q_1(:);
    xgrid_2 = xgrid_2(:);
    q_2 = q_2(:);

    lw1 = log(max(xgrid_1, realmin('double'))) .* q_1;
    lw2 = log(max(xgrid_2, realmin('double'))) .* q_2;
    lw1(xgrid_1 <= xfloor) = 0;   % take the s->0 limit (0), not log(realmin)*q
    lw2(xgrid_2 <= xfloor) = 0;

    ElogS1 = trapz(xgrid_1, lw1);
    ElogS2 = trapz(xgrid_2, lw2);

    val = (-2 / delta) * (ElogS2 - ElogS1 - log(max(F12, realmin('double'))));
end
