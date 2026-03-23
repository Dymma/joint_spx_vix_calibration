function idx = find_closest(x, x0)
% helper for node / strike matching in diagnostics or plotting
% should be deprecated and put in the function it self
[~, idx] = min(abs(x(:) - x0));
end
