function res = modelfree_consistency_check(spx1, spx2, vix, T1, T2)
%MODELFREE_CONSISTENCY_CHECK  True SPX/VIX eq-(39) gap from raw OTM option prices.
%
%   Computes the joint-calibration consistency condition WITHOUT any density
%   fit, tail extrapolation, or finite strike selection. The finite-target
%   check (finite_consistency_from_targets) replicates the log contract from a
%   handful of selected strikes and is badly biased by (a) the smile fit's
%   left-tail extrapolation and (b) coarse trapezoidal quadrature in the wings;
%   on 2018-08-01 that inflates the SPX log contract ~11% and flips the sign of
%   the reported gap. This function integrates the raw market OTM chains
%   directly, so it reports the economically correct basis.
%
%   eq-(39):   (X2 - X1) / delta  ==  E[V^2],   X(T) = E[-2 log(S_T / F_T)].
%
%   Static replication used (undiscounted prices o = price / DF):
%       X(T)   = 2 * \int_OTM  o(K) / K^2 dK              (log contract)
%       E[V^2] = Fvix^2 + 2 * \int_OTM o_vix(K) dK        (squared payoff)
%
%   INPUTS (each a struct describing one raw OTM chain)
%     spx1, spx2 : .K (strikes) .o (DISCOUNTED option price) .type ('c'/'p',
%                  cellstr or string) .F (forward) .DF (discount factor)
%     vix        : same fields, with .K and .F in DECIMAL VIX units (e.g. 0.14),
%                  matching SPX variance units. (Convert VIX points /100 first.)
%     T1, T2     : SPX maturities in YEARS (delta = T2 - T1, the VIX window).
%
%   OUTPUT res with fields: X1, X2, delta, spx_fwd_var, EV2, Fvix2,
%     gap_spx_minus_vix, rel_error (= (spx_fwd_var - EV2) / EV2).

    if T2 <= T1
        error('modelfree_consistency_check: need T2 > T1.');
    end

    X1 = log_contract(spx1);
    X2 = log_contract(spx2);
    delta = T2 - T1;
    spx_fwd_var = (X2 - X1) / delta;

    EV2 = vix_second_moment(vix);

    res = struct();
    res.X1 = X1;
    res.X2 = X2;
    res.delta = delta;
    res.spx_fwd_var = spx_fwd_var;     % eq-(39) LHS, annualized forward variance
    res.EV2 = EV2;                     % eq-(39) RHS
    res.Fvix2 = vix.F(1)^2;
    res.gap_spx_minus_vix = spx_fwd_var - EV2;
    res.rel_error = (spx_fwd_var - EV2) / EV2;
end

function X = log_contract(chain)
    [K, o, F] = otm_undisc(chain);
    if numel(K) < 3
        error('modelfree_consistency_check: too few OTM quotes for the log contract.');
    end
    X = 2 * trapz(K, o ./ K.^2);
end

function EV2 = vix_second_moment(chain)
    [K, o, F] = otm_undisc(chain);
    if numel(K) < 3
        error('modelfree_consistency_check: too few OTM VIX quotes for E[V^2].');
    end
    EV2 = F^2 + 2 * trapz(K, o);
end

function [K, o, F] = otm_undisc(chain)
    K  = chain.K(:);
    o  = chain.o(:);
    DF = chain.DF(1);
    F  = chain.F(1);
    typ = lower(string(chain.type(:)));

    is_otm = (typ == "p" & K <= F) | (typ == "c" & K >= F);
    K = K(is_otm);
    o = o(is_otm) / DF;                 % undiscount

    [K, ia] = unique(K);
    o = o(ia);
    good = isfinite(K) & isfinite(o) & K > 0 & o > 0;
    K = K(good);
    o = o(good);

    [K, idx] = sort(K);
    o = o(idx);
end
