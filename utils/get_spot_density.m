function out = get_spot_density(mkt_struct)
    
    % 1. UNPACK STRUCT
    K = mkt_struct.strikes;
    P_mkt = mkt_struct.prices;
    F = mkt_struct.F;
    T = mkt_struct.T;
    r = mkt_struct.r;
    df = exp(-r * T);

    % Grid must span beyond the lowest and highest strikes.
    K_min = min(K);
    K_max = max(K);
    S_min = K_min / mkt_struct.grid.expansion_factor;
    S_max = K_max * mkt_struct.grid.expansion_factor;
    
    % Create discrete grid nodes {S_j}
    N = mkt_struct.grid.n_knots;
    S_grid = linspace(S_min, S_max, N)';
    
    % We solve for probability masses 'p' such that Model_Prices approx Market_Prices
    % Model Price = df * Sum( p_j * Payoff(S_j) )
    
    % Payoff Matrix A: [NumOptions x NumGridPoints]
    A_payoff = zeros(length(K), N);
    
    for i = 1:length(K)
        if strcmp(mkt_struct.types{i}, 'Call')
            payoff = max(S_grid - K(i), 0);
        else
            payoff = max(K(i) - S_grid, 0);
        end
        A_payoff(i, :) = df * payoff';
    end
    
    % Constraint 1: Sum of probabilities = 1 (Eq 35)
    Aeq_1 = ones(1, N);
    beq_1 = 1;
    
    Aeq_2 = S_grid';
    beq_2 = F;
    
    Aeq = [Aeq_1; Aeq_2];
    beq = [beq_1; beq_2];
    
    % Inequality Constraints: Probabilities >= 0
    lb = zeros(N, 1);
    ub = ones(N, 1);
    
    % Use lsqlin to minimize norm(A*x - b)^2 subject to constraints
    options = optimoptions('lsqlin', 'Display', 'off', 'Algorithm', 'interior-point');
    
    p0 = ones(N, 1) / N;
    
    [prob_mass, resnorm, ~, exitflag] = lsqlin(A_payoff, P_mkt, [], [], Aeq, beq, lb, ub, p0, options);
    
    if exitflag < 0
        warning('Optimization did not converge!');
    end

    out = struct();
    out.grid = S_grid;
    out.prob_mass = prob_mass;
    out.density_values = prob_mass / (S_grid(2) - S_grid(1)); % q_j values
    out.pricing_error = resnorm;
end