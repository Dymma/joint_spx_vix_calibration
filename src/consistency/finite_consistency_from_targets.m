function cons = finite_consistency_from_targets(targets, F1, F2, FV_dec, delta)
    EL_S2 = finite_log_contract_from_targets(targets.K2, targets.C2, targets.Type2, F2, delta);
    EL_F12S1 = finite_log_contract_from_targets(targets.K1, targets.C1, targets.Type1, F2, delta);
    EV2_vix = finite_vix_second_moment(targets.KV, targets.CV, FV_dec);

    cons = struct();
    cons.F1 = F1;
    cons.F2 = F2;
    cons.FV = FV_dec;
    cons.delta = delta;
    cons.EV2_vix = EV2_vix;
    cons.EL_S2 = EL_S2;
    cons.EL_F12S1 = EL_F12S1;
    cons.EL_gap_spx = EL_S2 - EL_F12S1;
    cons.gap_vix_minus_spx = EV2_vix - cons.EL_gap_spx;
    % Relative error of the necessary condition, (LHS - RHS) / RHS, with
    % RHS = E^V[V^2].
    cons.rel_error = (cons.EL_gap_spx - EV2_vix) / EV2_vix;
end

function val = finite_log_contract_from_targets(K, V_undisc, type, log_anchor, delta)
    K = K(:);
    V_undisc = V_undisc(:);
    type = cellstr(string(type(:)));

    valid = isfinite(K) & isfinite(V_undisc) & V_undisc >= 0;
    K = K(valid);
    V_undisc = V_undisc(valid);
    type = type(valid);

    [K, ord] = sort(K);
    V_undisc = V_undisc(ord);
    type = type(ord);

    dK = strike_increments(K);
    kernel = dK ./ max(K.^2, eps);
    val = (-2 / delta) * log(max(log_anchor, eps)) + ...
          (2 / delta) * sum(kernel .* V_undisc, 'omitnan');
end

function val = finite_vix_second_moment(K_dec, C_dec, FV_dec)
    K_dec = K_dec(:);
    C_dec = C_dec(:);

    valid = isfinite(K_dec) & isfinite(C_dec) & C_dec >= 0;
    K_dec = K_dec(valid);
    C_dec = C_dec(valid);

    [K_dec, ord] = sort(K_dec);
    C_dec = C_dec(ord);

    otm = C_dec;
    below = K_dec < FV_dec;
    otm(below) = max(C_dec(below) - FV_dec + K_dec(below), 0);

    dK = strike_increments(K_dec);
    val = FV_dec^2 + 2 * sum(dK .* otm, 'omitnan');
end

function dK = strike_increments(K)
    K = K(:);
    n = numel(K);
    dK = zeros(n, 1);
    if n <= 1
        return;
    end

    dK(1) = K(2) - K(1);
    dK(end) = K(end) - K(end-1);
    if n > 2
        dK(2:end-1) = 0.5 * (K(3:end) - K(1:end-2));
    end
end
