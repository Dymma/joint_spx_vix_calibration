function results = plot_post_calibration(theta_params, sink_info, G, market, opts)
% PLOT_POST_CALIBRATION  Guyon (2020) Figures 9.1, 9.2, 9.3 + residual map.
%
% PRICING: Uses stable_wsum (= Sinkhorn's stable_weighted_sum, NO division).
% VISUALIZATION: Uses normalized w_star (shift-exp-normalize).
%
% Figure 9.1 (Smile calibration):
%   Top:    S1 smile, VIX smile, S2 smile  (Market dots vs Model line)
%   Bottom: E[(S2-S1)/S1 | S1,V]  and  E[(L(S2/S1)-V^2)/V^2 | S1,V]
%           (should be ~0 everywhere — Guyon shows ~1e-15)
%
% Figure 9.2 (Model properties):
%   Joint (S1,V), Local VIX, P(S2|S1,V), Norm. return R, Fwd-start smile
%
% Figure 9.3 (Optimal portfolio):
%   u1*(s1), uV*(v), u2*(s2), Delta_S*(s1,v), Delta_L*(s1,v)

    if nargin < 5, opts = struct(); end
    if ~isfield(opts, 'plot_smiles'),     opts.plot_smiles = true;     end
    if ~isfield(opts, 'plot_properties'), opts.plot_properties = true; end
    if ~isfield(opts, 'plot_portfolio'),  opts.plot_portfolio = true;  end
    if ~isfield(opts, 'plot_residuals'),  opts.plot_residuals = true;  end
    if ~isfield(opts, 'save_dir'),        opts.save_dir = '';          end
    if ~isfield(opts, 'visible'),         opts.visible = 'on';        end
    if ~isfield(opts, 'fig_prefix'),      opts.fig_prefix = 'guyon';  end
    if ~isfield(opts, 'fig_format'),      opts.fig_format = 'png';    end
    if ~isfield(opts, 'dpi'),             opts.dpi = 300;             end

    do_save = ~isempty(opts.save_dir);
    if do_save && ~exist(opts.save_dir, 'dir'), mkdir(opts.save_dir); end

    F1       = market.F1;
    F2       = market.F2;
    F12      = market.F12;
    Fvix_dec = market.Fvix_dec;
    delta    = market.delta;
    T_val    = market.T_val;
    T2_val   = market.T2_val;

    K1_sink = sink_info.K1(:);        C1_sink = sink_info.C1_target(:);
    Kv_sink = sink_info.KV(:);        Cv_sink = sink_info.CV_target(:);
    K2_sink = sink_info.K2(:);        C2_sink = sink_info.C2_target(:);

    disp(table(Kv_sink(1:min(10,end)), Cv_sink(1:min(10,end)), ...
    'VariableNames', {'KV_sink', 'CV_sink'}));

    theta = theta_params.theta;
    nT = G.nT;  nv = G.nv;  nz = G.nz;

    % =====================================================================
    % 1. Build log_base_w IDENTICALLY to guyon_sinkhorn.m
    % =====================================================================
    w_s = max(G.mu1 .* G.ws, 1e-300);
    w_v = max(G.muV .* G.wv, 1e-300);
    w_z = max(G.wz, 1e-300);

    log_base_w = reshape(log(w_s), [nT,1,1]) + ...
                 reshape(log(w_v), [1,nv,1]) + ...
                 reshape(log(w_z), [1,1,nz]);
    log_w_full = log_base_w + theta;

    all_lw = log_w_full(:);
    mx_all = max(all_lw(isfinite(all_lw)));
    log_Z = mx_all + log(sum(exp(all_lw(isfinite(all_lw)) - mx_all)));

    log_w_full = log_w_full - log_Z;
    % S2 grid and L values
    s1_3 = reshape(G.s1, [nT,1,1]);
    v_3  = reshape(G.v,  [1,nv,1]);
    z_3  = reshape(G.z,  [1,1,nz]);
    sqrt_d = sqrt(delta);
    log_ratio = v_3 .* sqrt_d .* z_3 - v_3.^2 .* delta / 2;
    log_ratio = repmat(log_ratio, [nT, 1, 1]);
    s2 = F12 .* s1_3 .* exp(log_ratio);
    L_val = -2 / delta .* log_ratio;

    % =====================================================================
    % 2. Marginalize in log-space (same as Sinkhorn)
    % =====================================================================
    log_R_s1 = zeros(nT, 1);
    for j = 1:nT
        slice = reshape(log_w_full(j,:,:), [], 1);
        mx = max(slice);
        if isfinite(mx)
            log_R_s1(j) = mx + log(sum(exp(slice - mx)));
        else
            log_R_s1(j) = -inf;
        end
    end

    log_R_v = zeros(nv, 1);
    for l = 1:nv
        slice = reshape(log_w_full(:,l,:), [], 1);
        mx = max(slice);
        if isfinite(mx)
            log_R_v(l) = mx + log(sum(exp(slice - mx)));
        else
            log_R_v(l) = -inf;
        end
    end

    % Normalization check
    all_lw = log_w_full(:);
    fin_lw = all_lw(isfinite(all_lw));
    mx_all = max(fin_lw);
    log_Z = mx_all + log(sum(exp(fin_lw - mx_all)));
    fprintf('Mass check: exp(log_Z) = %.12f\n', exp(log_Z));

    % =====================================================================
    % 3. FITTED PRICES via stable_wsum (= Sinkhorn's method, NO division)
    % =====================================================================
    C1_fitted = zeros(size(K1_sink));
    for i = 1:numel(K1_sink)
        C1_fitted(i) = stable_wsum(max(G.s1 - K1_sink(i), 0), log_R_s1);
    end

    % Debug Plot
    fh_s1_price = figure('Color','w','Position',[100 100 800 450],'Visible',opts.visible);
    plot(K1_sink, C1_sink, 'ro', 'MarkerFaceColor', 'r'); hold on;
    plot(K1_sink, C1_fitted, 'b-', 'LineWidth', 1.5);
    xlabel('SPX strike');
    ylabel('Undiscounted call price');
    title('SPX T1 call prices: market vs model');
    legend('Market', 'Model', 'Location', 'best');
    grid on;
    save_fig(fh_s1_price, opts, 'spx_t1_price_comparison');

    Cv_fitted = zeros(size(Kv_sink));
    for i = 1:numel(Kv_sink)
        Cv_fitted(i) = stable_wsum(max(G.v - Kv_sink(i), 0), log_R_v);
    end

    fhv = figure('Color','w','Position',[200 200 700 450],'Visible',opts.visible);
    plot(Kv_sink*100, Cv_sink*100, 'ro', 'MarkerFaceColor','r'); hold on;
    plot(Kv_sink*100, Cv_fitted*100, 'b-', 'LineWidth', 1.5);
    xlabel('VIX strike (%)');
    ylabel('Undiscounted call price (pts)');
    title('VIX call prices: market vs model');
    legend('Market','Model','Location','Best');
    grid on;
    save_fig(fhv, opts, 'vix_price_comparison');

    log_w_flat = log_w_full(:);
    s2_flat = s2(:);
    C2_fitted = zeros(size(K2_sink));
    for i = 1:numel(K2_sink)
        C2_fitted(i) = stable_wsum(max(s2_flat - K2_sink(i), 0), log_w_flat);
    end

    results.C1_fitted = C1_fitted;
    results.Cv_fitted = Cv_fitted;
    results.C2_fitted = C2_fitted;

    % Price errors
    print_err('S1',  C1_fitted, C1_sink);
    print_err('VIX', Cv_fitted, Cv_sink);
    print_err('S2',  C2_fitted, C2_sink);

    % =====================================================================
    % 4. Normalized w_star for VISUALIZATION
    % =====================================================================
    mx = max(log_w_full(:));
    w_star = exp(log_w_full - mx);
    w_star = w_star / sum(w_star(:));
    w_jl = sum(w_star, 3);
    w_thresh = max(w_jl(:)) * 5e-8;
    live = w_jl(:) >= w_thresh;
    n_live = sum(live);
    fprintf('Live nodes: %d/%d\n', n_live, numel(live));

    % =====================================================================
    % 5. Conditional moments (per-node, log-space normalized per z)
    %    E[(S2-S1)/S1 | S1,V]  — martingale: should be F12-1 ≈ 0
    %    E[(L(S2/S1)-V^2)/V^2 | S1,V]  — dispersion: should be 0
    % =====================================================================
    mart_cond = zeros(nT, nv);   % E[(S2-S1)/S1 | S1,V]
    disp_cond = zeros(nT, nv);   % E[(L(S2/S1)-V^2)/V^2 | S1,V]
    for j = 1:nT
        for l = 1:nv
            log_wz = squeeze(log_w_full(j,l,:));
            mx_jl = max(log_wz);
            if ~isfinite(mx_jl), continue; end
            wn = exp(log_wz - mx_jl);
            wn = wn / sum(wn);
            s2_jl = squeeze(s2(j,l,:));
            L_jl  = squeeze(L_val(j,l,:));
            mart_cond(j,l) = sum((s2_jl - F12*G.s1(j)) .* wn) / (F12*G.s1(j));
            if G.v(l) > 1e-8
                disp_cond(j,l) = sum((L_jl - G.v(l)^2) .* wn) / G.v(l)^2;
            end
        end
    end

    mart_max = max(abs(mart_cond(live)));
    disp_max = max(abs(disp_cond(live)));
    fprintf('Martingale (live): median=%.2e, max=%.2e\n', ...
        median(abs(mart_cond(live))), mart_max);
    fprintf('Dispersion (live): median=%.2e, max=%.2e\n', ...
        median(abs(disp_cond(live))), disp_max);

    results.mart_cond = mart_cond;
    results.disp_cond = disp_cond;

    % =====================================================================
    % 6. Local VIX: VIXloc^2(s1) = E[V^2 | S1=s1]
    % =====================================================================
    p_s1_marginal = sum(w_jl, 2);
    VIXloc_sq = zeros(nT, 1);
    for j = 1:nT
        if p_s1_marginal(j) > 1e-30
            wn = w_jl(j,:)' / p_s1_marginal(j);
            VIXloc_sq(j) = sum(G.v.^2 .* wn);
        end
    end
    VIXloc = sqrt(VIXloc_sq) * 100;
    results.p_s1_v = w_jl;
    results.VIXloc = VIXloc;

    % =====================================================================
    % 7. Normalized return R = ln(S2/(F12*S1))/(V*sqrt(tau)) + V*sqrt(tau)/2
    % =====================================================================
    w_all = w_star(:);
    R_all = zeros(nT*nv*nz, 1);
    idx = 0;
    for j = 1:nT
        for l = 1:nv
            for k = 1:nz
                idx = idx + 1;
                vl = G.v(l);
                if vl > 1e-6
                    lr = log(s2(j,l,k) / (F12*G.s1(j)));
                    R_all(idx) = lr/(vl*sqrt_d) + vl*sqrt_d/2;
                end
            end
        end
    end
    E_R  = sum(R_all .* w_all);
    E_R2 = sum(R_all.^2 .* w_all);
    E_R3 = sum(R_all.^3 .* w_all);
    std_R  = sqrt(max(E_R2 - E_R^2, 0));
    skew_R = (E_R3 - 3*E_R*E_R2 + 2*E_R^3) / max(std_R^3, 1e-20);
    fprintf('Normalized return: mean=%.4f, std=%.4f, skew=%.4f\n', E_R, std_R, skew_R);
    results.R_all = R_all; results.w_all = w_all;
    results.R_mean = E_R; results.R_std = std_R; results.R_skew = skew_R;

    % =====================================================================
    % 8. Forward-starting smile: IV of (S2/(F12*S1) - K)+
    % =====================================================================
    K_fwd = linspace(0.7, 1.4, 50)';
    C_fwd = zeros(size(K_fwd));
    ratio_all = s2 ./ (F12 .* repmat(s1_3, [1,nv,nz]));
    for i = 1:numel(K_fwd)
        pay = max(ratio_all(:) - K_fwd(i), 0);
        C_fwd(i) = stable_wsum(pay, log_w_flat);
    end
    iv_fwd = zeros(size(K_fwd));
    for i = 1:numel(K_fwd)
        iv_fwd(i) = bs_iv(1, K_fwd(i), delta, C_fwd(i));
    end
    results.K_fwd = K_fwd; results.C_fwd = C_fwd; results.iv_fwd = iv_fwd;

    % =====================================================================
    % 9. DS/DL residual map
    % =====================================================================
    res_map = zeros(nT, nv);
    for j = 1:nT
        for l = 1:nv
            log_wz = squeeze(log_w_full(j,l,:));
            mx_jl = max(log_wz);
            if ~isfinite(mx_jl), continue; end
            wn = exp(log_wz - mx_jl); wn = wn / sum(wn);
            hS = squeeze(s2(j,l,:)) - F12*G.s1(j);
            hL = squeeze(L_val(j,l,:)) - G.v(l)^2;
            res_map(j,l) = max(abs(sum(hS.*wn)), abs(sum(hL.*wn)));
        end
    end
    res_map_masked = res_map;
    res_map_masked(w_jl < w_thresh) = NaN;

    live_res = res_map_masked(~isnan(res_map_masked));
    fprintf('DS/DL residual: median=%.2e, 95th=%.2e, max=%.2e\n', ...
        median(live_res(:)), quantile(live_res(:),0.95), max(live_res(:)));
    results.res_map = live_res;
    results.w_star = w_star; results.s2 = s2; results.L_val = L_val; results.w_jl = w_jl;

    % =====================================================================
    % FIGURE 9.1: Smile calibration (matches Guyon paper exactly)
    %   Top:    S1, VIX, S2 smiles
    %   Bottom: E[(S2-S1)/S1|S1,V]  and  E[(L(S2/S1)-V^2)/V^2|S1,V]
    % =====================================================================
    if opts.plot_smiles
        fh = figure('Color','w','Position',[50 300 1500 750],'Visible',opts.visible);

        % --- Top row: smiles ---
        subplot(2,3,1);
        plot_smile(K1_sink, C1_sink, C1_fitted, F1, T_val, 0.7, 1.3);
        title(sprintf('Smile of SPX as of %s, T_1 = %.0f days', ...
            datestr(market.t_snap,'mmm d, yyyy'), T_val*365));

        subplot(2,3,2);
        plot_smile_vix(Kv_sink, Cv_sink, Cv_fitted, Fvix_dec, T_val);
        title(sprintf('Smile of VIX as of %s, T_1 = %.0f days', ...
            datestr(market.t_snap,'mmm d, yyyy'), T_val*365));

        subplot(2,3,3);
        plot_smile(K2_sink, C2_sink, C2_fitted, F2, T2_val, 0.7, 1.3);
        title(sprintf('Smile of SPX as of %s, T_2 = %.0f days', ...
            datestr(market.t_snap,'mmm d, yyyy'), T2_val*365));

        % --- Bottom row: conditional prices (Guyon style) ---
        % Mask dead nodes
        mart_plot = mart_cond;
        disp_plot = disp_cond;
        mart_plot(w_jl < w_thresh) = NaN;
        disp_plot(w_jl < w_thresh) = NaN;

        subplot(2,3,4);
        surf(G.s1, G.v*100, mart_plot', 'EdgeColor','none');
        xlabel('S_1'); ylabel('V');
        title(sprintf('Price of (S_2-S_1)/S_1 given (S_1,V)'));
        colorbar; view([-30 25]);

        subplot(2,3,5);
        surf(G.s1, G.v*100, disp_plot', 'EdgeColor','none');
        xlabel('S_1'); ylabel('V');
        title(sprintf('Price of (L(S_2/S_1)-V^2)/V^2 given (S_1,V)'));
        colorbar; view([-30 25]);

        % Info panel
        subplot(2,3,6); axis off;
        if isfield(market,'t_snap')
            text(.05,.90,sprintf('Date: %s', string(market.t_snap)),'FontSize',10);
        end
        text(.05,.75,sprintf('F_1=%.2f, VIX=%.2f%%', F1, Fvix_dec*100),'FontSize',10);
        text(.05,.60,sprintf('Live nodes: %d / %d', n_live, numel(live)),'FontSize',10);
        text(.05,.45,sprintf('Mart max (live): %.2e', mart_max),'FontSize',10);
        text(.05,.30,sprintf('Disp max (live): %.2e', disp_max),'FontSize',10);

        sgtitle('Figure 9.1: Smile calibration','FontSize',14,'FontWeight','bold');
        save_fig(fh, opts, 'smile_calibration');
        results.fig_smiles = fh;
    end

    % =====================================================================
    % FIGURE 9.2: Model properties (matches Guyon paper)
    % =====================================================================
    if opts.plot_properties
        fh = figure('Color','w','Position',[50 50 1300 900],'Visible',opts.visible);

        % Joint (S1,V)
        subplot(2,3,1);
        imagesc(G.s1, G.v*100, w_jl');
        set(gca,'YDir','normal');
        xlabel('S_1'); ylabel('V');
        title(sprintf('Joint density of (S_1,V)'));
        colorbar;

        % Local VIX
        subplot(2,3,2);
        plot(G.s1, VIXloc, '-k', 'LineWidth', 2);
        xlabel('S_1'); ylabel('VIX_{loc} (%)');
        title('Local VIX');
        grid on;

        % Conditional distribution P(S2|S1,V)
        subplot(2,3,3);
        s1_q = quantile(G.s1, [.2 .5 .8]);
        v_q  = quantile(G.v, [.2 .5 .8]);
        cols = lines(12); ci = 0; legs = {};
        for si = 1:3
            [~, ji] = min(abs(G.s1 - s1_q(si)));
            for vi = 1:3
                [~, li] = min(abs(G.v - v_q(vi)));
                ci = ci + 1;
                w_c = squeeze(w_star(ji, li, :));
                if sum(w_c) < 1e-30, continue; end
                wn = w_c / sum(w_c);
                sv = squeeze(s2(ji, li, :));
                [ss, o] = sort(sv);
                plot(ss, wn(o), '-', 'Color', cols(ci,:), 'LineWidth', 1); hold on;
                legs{end+1} = sprintf('%.0f,%.1f%%', G.s1(ji), G.v(li)*100);
            end
        end
        xlabel('S_2'); ylabel('Weight');
        title('Distribution of S_2 given (S_1,V)');
        if numel(legs) <= 12, legend(legs, 'Location','Best', 'FontSize',6); end
        grid on;

        % Normalized return
        subplot(2,3,4);
        Re = linspace(-4, 4, 80);
        Rc = (Re(1:end-1) + Re(2:end)) / 2;
        Rh = zeros(numel(Rc), 1);
        for i = 1:numel(Rc)
            m = R_all >= Re(i) & R_all < Re(i+1);
            Rh(i) = sum(w_all(m));
        end
        Rh = Rh / (Re(2) - Re(1));
        bar(Rc, Rh, 1, 'FaceColor',[.3 .5 .8], 'EdgeColor','none'); hold on;
        plot(Rc, normpdf(Rc), 'r--', 'LineWidth', 2);
        xlabel('R'); ylabel('Density');
        title(sprintf('Distribution of R (skew=%.2f)', skew_R));
        legend('\mu^*', 'N(0,1)', 'Location','Best');
        grid on;

        % Forward-starting smile
        subplot(2,3,5);
        vld = iv_fwd > 0 & isfinite(iv_fwd);
        plot(K_fwd(vld), iv_fwd(vld)*100, '-k', 'LineWidth', 2);
        xlabel('K'); ylabel('IV (%)');
        title(sprintf('Implied vol of (S_2/S_1-K)_+'));
        grid on;

        % Summary
        subplot(2,3,6); axis off;
        text(.05,.85,sprintf('R: mean=%.3f std=%.3f skew=%.3f', E_R, std_R, skew_R),'FontSize',10);
        text(.05,.65,sprintf('Grid: %dx%dx%d', nT, nv, nz),'FontSize',10);
        text(.05,.45,sprintf('\\delta = %.1f days', delta*365),'FontSize',10);

        sgtitle('Figure 9.2: Model properties','FontSize',14,'FontWeight','bold');
        save_fig(fh, opts, 'model_properties');
        results.fig_properties = fh;
    end

    % =====================================================================
    % FIGURE 9.3: Optimal portfolio (matches Guyon paper)
    %   u1*(s1) = Σ a1_K (s1-K)+     (call portfolio only, no linear term)
    %   uV*(v)  = Σ aV_K (v-K)+
    %   u2*(s2) = Σ a2_K (s2-K)+
    %   Delta_S*(s1,v), Delta_L*(s1,v)
    % =====================================================================
    if opts.plot_portfolio
        fh = figure('Color','w','Position',[100 100 1400 750],'Visible',opts.visible);

        % u1*(s1) = sum a1_K (s1-K)+
        s1_p = linspace(min(G.s1), max(G.s1), 500)';
        u1_v = zeros(size(s1_p));
        for i = 1:numel(K1_sink)
            u1_v = u1_v + theta_params.a1(i) .* max(s1_p - K1_sink(i), 0);
        end
        subplot(2,3,1);
        plot(s1_p, u1_v, '-b', 'LineWidth', 2);
        xlabel('S_1'); ylabel('u_1^*');
        title(sprintf('Function u_1^*(s_1)'));
        grid on;

        % uV*(v) = sum aV_K (v-K)+
        v_p = linspace(min(G.v), max(G.v), 500)';
        uV_v = zeros(size(v_p));
        for i = 1:numel(Kv_sink)
            uV_v = uV_v + theta_params.aV(i) .* max(v_p - Kv_sink(i), 0);
        end
        subplot(2,3,2);
        plot(v_p*100, uV_v, '-r', 'LineWidth', 2);
        xlabel('V'); ylabel('u_V^*');
        title(sprintf('Function u_V^*(v)'));
        grid on;

        % u2*(s2) = sum a2_K (s2-K)+
        s2_p = linspace(quantile(s2(:),.001), quantile(s2(:),.999), 500)';
        u2_v = zeros(size(s2_p));
        for i = 1:numel(K2_sink)
            u2_v = u2_v + theta_params.a2(i) .* max(s2_p - K2_sink(i), 0);
        end
        subplot(2,3,3);
        plot(s2_p, u2_v, '-g', 'LineWidth', 2);
        xlabel('S_2'); ylabel('u_2^*');
        title(sprintf('Function u_2^*(s_2)'));
        grid on;

        % Delta_S*(s1,v)
        subplot(2,3,4);
        surf(G.s1, G.v*100, theta_params.DS', 'EdgeColor','none');
        xlabel('S_1'); ylabel('V');
        title(sprintf('Function \\Delta_S^*(s_1,v)'));
        colorbar; view([-30 25]);

        % Delta_L*(s1,v)
        subplot(2,3,5);
        surf(G.s1, G.v*100, theta_params.DL', 'EdgeColor','none');
        xlabel('S_1'); ylabel('V');
        title(sprintf('Function \\Delta_L^*(s_1,v)'));
        colorbar; view([-30 25]);

        % Summary
        subplot(2,3,6); axis off;
        text(.05,.92,'\theta^*','FontSize',14,'FontWeight','bold');
        text(.05,.78,sprintf('c = %.4f', theta_params.c),'FontSize',10);
        text(.05,.66,sprintf('\\Delta^0_S = %.6f', theta_params.D0S),'FontSize',10);
        text(.05,.54,sprintf('\\Delta^0_V = %.4f', theta_params.D0V),'FontSize',10);
        text(.05,.42,sprintf('a^1: [%.3f, %.3f]', min(theta_params.a1), max(theta_params.a1)),'FontSize',10);
        text(.05,.30,sprintf('a^V: [%.3f, %.3f]', min(theta_params.aV), max(theta_params.aV)),'FontSize',10);
        text(.05,.18,sprintf('a^2: [%.3f, %.3f]', min(theta_params.a2), max(theta_params.a2)),'FontSize',10);

        sgtitle('Figure 9.3: Optimal portfolio','FontSize',14,'FontWeight','bold');
        save_fig(fh, opts, 'optimal_portfolio');
        results.fig_portfolio = fh;
    end

    % =====================================================================
    % RESIDUAL MAP
    % =====================================================================
    if opts.plot_residuals
    fh = figure('Color','w','Position',[200 200 600 450],'Visible',opts.visible);

    Zplot = res_map;
    Zplot(w_jl < w_thresh) = NaN;   % mask negligible-mass nodes

    surf(G.s1, G.v*100, log10(max(Zplot', 1e-16)), 'EdgeColor','none');
    xlabel('S_1');
    ylabel('VIX (%)');
    zlabel('log_{10}(res)');
    title('DS/DL residual map');
    colorbar;
    view([-30 25]);

    save_fig(fh, opts, 'residual_map');
    results.fig_residuals = fh;

    live_res = Zplot(~isnan(Zplot));
    fprintf('DS/DL residual: median=%.2e, 95th=%.2e, max=%.2e\n', ...
        median(live_res), quantile(live_res,0.95), max(live_res));

    finite_mask = isfinite(Zplot);
    Zrank = Zplot;
    Zrank(~finite_mask) = -Inf;

    [wv, wi] = maxk(Zrank(:), 10);
    good = isfinite(wv) & wv > -Inf;
    wv = wv(good);
    wi = wi(good);

    [wj, wl] = ind2sub([nT,nv], wi);

    fprintf('\nWorst 10 DS/DL nodes:\n');
    for ii = 1:numel(wv)
        fprintf('  s1=%.0f, VIX=%.1f%%: res=%.4f\n', ...
            G.s1(wj(ii)), G.v(wl(ii))*100, wv(ii));
    end
end
end


%% ================== SMILE PLOT HELPERS ==================
function plot_smile(K, C_mkt, C_fit, F, T, lo_frac, hi_frac)
    otm = K >= lo_frac*F & K <= hi_frac*F;
    Kp = K(otm); Cm = C_mkt(otm); Cf = C_fit(otm);

    iv_m = arrayfun(@(k,c) bs_iv(F,k,T,c), Kp, Cm);
    iv_f = arrayfun(@(k,c) bs_iv(F,k,T,c), Kp, Cf);

    ok = iv_m > 0.01 & iv_f > 0.01 & isfinite(iv_m) & isfinite(iv_f);

    plot(Kp(ok), iv_m(ok)*100, 'ro', 'MarkerSize',5, 'MarkerFaceColor','r'); hold on;
    plot(Kp(ok), iv_f(ok)*100, 'b-', 'LineWidth', 1.5);
    xlabel('Strike'); ylabel('IV (%)');
    legend('Market','Model','Location','Best'); grid on;
end

function plot_smile_vix(K, C_mkt, C_fit, F, T)
    iv_m = arrayfun(@(k,c) black76_iv_call(F,k,T,c), K, C_mkt);
    iv_f = arrayfun(@(k,c) black76_iv_call(F,k,T,c), K, C_fit);

    intrinsic = max(F - K, 0);
    extr_m = C_mkt - intrinsic;
    extr_f = C_fit - intrinsic;

    ok = isfinite(iv_m) & isfinite(iv_f) & iv_m > 0.01 & iv_f > 0.01;
    ok = ok & K >= 0.7*F & K <= 2.0*F;
    ok = ok & extr_m > 5e-4 & extr_f > 5e-4;

    plot(K(ok)*100, iv_m(ok)*100, 'ro', 'MarkerSize',5, 'MarkerFaceColor','r'); hold on;
    plot(K(ok)*100, iv_f(ok)*100, 'b-', 'LineWidth', 1.5);
    xlabel('VIX strike (%)'); ylabel('IV (%)');
    legend('Market','Model','Location','Best'); grid on;
end

function print_err(label, fitted, target)
    if isempty(target), return; end

    abs_err = abs(fitted - target);
    rel_err = abs_err ./ max(target, 1e-6);

    liquid = target > max(1e-4, 0.01 * max(target));

    fprintf('Post-calib %s abs err: max=%.2e, mean=%.2e\n', ...
        label, max(abs_err), mean(abs_err));
    fprintf('Post-calib %s rel err (liquid): max=%.2e, mean=%.2e  (%d liquid)\n', ...
        label, max(rel_err(liquid)), mean(rel_err(liquid)), sum(liquid));
end


%% ================== CORE HELPERS ==================

function val = stable_wsum(g, log_w)
% Identical to Sinkhorn's stable_weighted_sum. NO division by Z.
    mask = g(:) ~= 0 & isfinite(log_w(:));
    if ~any(mask), val = 0; return; end
    g_m = g(mask);
    lw_m = log_w(mask);
    mx = max(lw_m);
    val = sum(g_m .* exp(lw_m - mx)) * exp(mx);
end

function save_fig(fh, opts, name)
    if isempty(opts.save_dir), return; end
    fname = fullfile(opts.save_dir, [opts.fig_prefix '_' name]);
    switch lower(opts.fig_format)
        case 'png', exportgraphics(fh, [fname '.png'], 'Resolution', opts.dpi);
        case 'pdf', exportgraphics(fh, [fname '.pdf'], 'ContentType', 'vector');
        case 'eps', exportgraphics(fh, [fname '.eps'], 'ContentType', 'vector');
        case 'fig', savefig(fh, [fname '.fig']);
        otherwise,  print(fh, [fname '.' opts.fig_format], ['-d' opts.fig_format], ['-r' num2str(opts.dpi)]);
    end
    fprintf('  Saved: %s.%s\n', fname, opts.fig_format);
end

function iv = bs_iv(F,K,T,C)
    if ~isscalar(C)||C<=0||~isfinite(C), iv=NaN; return; end
    if C<=max(F-K,0)+1e-14, iv=1e-12; return; end
    lo=1e-6; hi=10;
    flo=bs_p(F,K,T,lo)-C; fhi=bs_p(F,K,T,hi)-C;
    if flo*fhi>0, hi=50; fhi=bs_p(F,K,T,hi)-C;
        if flo*fhi>0, iv=NaN; return; end; end
    for it=1:100
        mid=(lo+hi)/2; fm=bs_p(F,K,T,mid)-C;
        if abs(fm)<1e-14, iv=mid; return; end
        if flo*fm<=0, hi=mid; else, lo=mid; flo=fm; end
    end
    iv=(lo+hi)/2;
end

function p = bs_p(F,K,T,s)
    if s<=0, p=max(F-K,0); return; end
    v=s*sqrt(max(T,1e-20));
    d1=(log(F/K)+.5*v^2)/v; d2=d1-v;
    p=F*.5*(1+erf(d1/sqrt(2)))-K*.5*(1+erf(d2/sqrt(2)));
end

function iv = black76_iv_call(F,K,T,C)
    if ~isscalar(C) || C <= 0 || ~isfinite(C)
        iv = NaN; return;
    end
    if C <= max(F-K,0) + 1e-14
        iv = 1e-12; return;
    end

    lo = 1e-8;
    hi = 10;
    flo = black76_price(F,K,T,lo) - C;
    fhi = black76_price(F,K,T,hi) - C;

    if flo * fhi > 0
        hi = 50;
        fhi = black76_price(F,K,T,hi) - C;
        if flo * fhi > 0
            iv = NaN; return;
        end
    end

    for it = 1:100
        mid = 0.5 * (lo + hi);
        fm  = black76_price(F,K,T,mid) - C;
        if abs(fm) < 1e-14
            iv = mid; return;
        end
        if flo * fm <= 0
            hi = mid;
        else
            lo = mid;
            flo = fm;
        end
    end
    iv = 0.5 * (lo + hi);
end

function p = black76_price(F,K,T,sigma)
    if sigma <= 0
        p = max(F-K,0);
        return;
    end
    vol = sigma * sqrt(max(T,1e-20));
    d1 = (log(F./K) + 0.5 * vol.^2) ./ vol;
    d2 = d1 - vol;
    Nd1 = 0.5 * (1 + erf(d1 / sqrt(2)));
    Nd2 = 0.5 * (1 + erf(d2 / sqrt(2)));
    p = F .* Nd1 - K .* Nd2;
end