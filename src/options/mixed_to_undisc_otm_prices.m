function [V_undisc, targetType] = mixed_to_undisc_otm_prices(K, Vdisc, optType, F, DF)
    K = K(:);
    Vdisc = Vdisc(:);
    optType = cellstr(string(optType(:)));

    V_undisc = nan(size(K));
    targetType = repmat({'c'}, size(K));

    for ii = 1:numel(K)
        if ~isfinite(K(ii)) || ~isfinite(Vdisc(ii)) || Vdisc(ii) < 0
            continue;
        end

        want_put = K(ii) < F;
        if want_put
            targetType{ii} = 'p';
        end

        quote_undisc = Vdisc(ii) / DF;
        if strcmpi(optType{ii}, targetType{ii})
            V_undisc(ii) = quote_undisc;
        elseif strcmpi(optType{ii}, 'p') && strcmpi(targetType{ii}, 'c')
            V_undisc(ii) = quote_undisc + (F - K(ii));
        elseif strcmpi(optType{ii}, 'c') && strcmpi(targetType{ii}, 'p')
            V_undisc(ii) = quote_undisc - (F - K(ii));
        else
            error('Unknown option type at index %d: %s', ii, optType{ii});
        end

        if V_undisc(ii) < 0 && V_undisc(ii) > -1e-10
            V_undisc(ii) = 0;
        end
    end
end
