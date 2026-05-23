function C_undisc = mixed_to_undisc_calls(K, Vdisc, optType, F, DF)
    K = K(:);
    Vdisc = Vdisc(:);
    optType = cellstr(string(optType(:)));

    C_undisc = nan(size(K));
    for ii = 1:numel(K)
        if ~isfinite(K(ii)) || ~isfinite(Vdisc(ii)) || Vdisc(ii) < 0
            continue;
        end

        if strcmpi(optType{ii}, 'c')
            C_undisc(ii) = Vdisc(ii) / DF;
        elseif strcmpi(optType{ii}, 'p')
            C_undisc(ii) = Vdisc(ii) / DF + (F - K(ii));
        else
            error('Unknown option type at index %d: %s', ii, optType{ii});
        end
    end
end
