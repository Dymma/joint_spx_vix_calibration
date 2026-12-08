function legs = load_guyon_strikes_csv(csv_path, snapshot_date)
%LOAD_GUYON_STRIKES_CSV  Guyon's exact Fig-9.1 strikes + market quotes.
%
%   legs = load_guyon_strikes_csv(csv_path, snapshot_date)
%
%   Reads data/guyon_2018_strikes.csv -- the curated set of strikes, OTM
%   option mid prices and implied vols that Guyon (Fig 9.1) actually used --
%   and returns one struct per leg so the calibration can be built from HIS
%   data rather than re-deriving quotes from AllData.mat.
%
%   Output: struct with fields SPX_T1, VIX, SPX_T2, each a struct with
%       .K        strike
%       .mid      market (discounted) OTM option mid price
%       .opt_type cellstr 'c'/'p' (the OTM side, from opt_type_OTM)
%       .forward  leg forward / future (scalar)
%       .tau_d    days to expiry (scalar)
%       .iv_pct   market implied vol (%)
%       .guyon_fig_iv_pct  IV read off Guyon's published figure (%)
%
%   The CSV carries no discount factor / spot / dividend; the caller keeps
%   sourcing F, DF, T, S0, q from the AllData slice for the same date and
%   maturity (rates/dividends are not Guyon-smile-specific).

    if nargin < 2, snapshot_date = ""; end
    T = readtable(csv_path, 'TextType', 'string');

    if strlength(string(snapshot_date)) > 0
        T = T(T.snapshot_date == string(snapshot_date), :);
        if isempty(T)
            error('No rows in %s for snapshot_date=%s.', csv_path, string(snapshot_date));
        end
    end

    legs = struct();
    for leg = ["SPX_T1", "VIX", "SPX_T2"]
        sub = T(T.leg == leg, :);
        if isempty(sub)
            error('Leg %s not found in %s.', leg, csv_path);
        end
        sub = sortrows(sub, 'strike');

        s = struct();
        s.K        = double(sub.strike);
        s.mid      = double(sub.mid);
        s.opt_type = cellstr(lower(strtrim(string(sub.opt_type_OTM))));
        s.forward  = double(sub.forward(1));
        s.tau_d    = double(sub.tau_d(1));
        s.iv_pct   = double(sub.iv_pct);
        s.guyon_fig_iv_pct = double(sub.guyon_fig_iv_pct);
        legs.(leg) = s;
    end
end
