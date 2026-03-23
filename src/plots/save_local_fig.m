function save_local_fig(fh, save_dir, base_name, dpi)
if nargin < 4 || isempty(dpi), dpi = 300; end
if isempty(save_dir), return; end
if ~exist(save_dir, 'dir'), mkdir(save_dir); end
fname = fullfile(save_dir, [base_name '.png']);
exportgraphics(fh, fname, 'Resolution', dpi);
fprintf('  Saved: %s\n', fname);
end
