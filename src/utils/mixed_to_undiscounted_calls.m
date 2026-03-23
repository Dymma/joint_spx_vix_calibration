function C_undisc = mixed_to_undiscounted_calls(K, Vdisc, OptType, F, DF)
K = K(:); Vdisc = Vdisc(:);
if isstring(OptType) || ischar(OptType), OptType = cellstr(OptType); end
OptType = lower(strtrim(OptType(:)));
C_undisc = zeros(size(K));
for i = 1:numel(K)
    if strcmp(OptType{i}, 'c')
        C_undisc(i) = Vdisc(i) / DF;
    elseif strcmp(OptType{i}, 'p')
        C_undisc(i) = Vdisc(i) / DF + (F - K(i));
    else
        error('OptType must be c/p');
    end
end
end
