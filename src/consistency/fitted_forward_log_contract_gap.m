function val = fitted_forward_log_contract_gap(xgrid_1, q_1, xgrid_2, q_2, F12, delta)
    if delta <= 0
        error('Delta must be positive in fitted_forward_log_contract_gap.');
    end

    xgrid_1 = xgrid_1(:);
    q_1 = q_1(:);
    xgrid_2 = xgrid_2(:);
    q_2 = q_2(:);

    ElogS1 = trapz(xgrid_1, log(max(xgrid_1, realmin('double'))) .* q_1);
    ElogS2 = trapz(xgrid_2, log(max(xgrid_2, realmin('double'))) .* q_2);

    val = (-2 / delta) * (ElogS2 - ElogS1 - log(max(F12, realmin('double'))));
end
