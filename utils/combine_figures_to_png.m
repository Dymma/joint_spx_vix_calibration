function combine_figures_to_png(fig_handles, filepath, dpi)
% COMBINE_FIGURES_TO_PNG  Tile multiple figures into a single PNG.
%
%   combine_figures_to_png(figs, 'path/to/output.png', 300)
%
%   Captures each figure as a temporary image, tiles them into a grid,
%   saves to filepath, and closes the original figures.
%
%   Layout: 1-2 figs => side by side,  3-4 figs => 2x2 grid

    if nargin < 3, dpi = 300; end

    n = numel(fig_handles);
    if n == 0, return; end

    % Ensure output directory exists
    [outdir, ~, ~] = fileparts(filepath);
    if ~isempty(outdir) && ~exist(outdir, 'dir')
        mkdir(outdir);
    end

    % Capture each figure as temporary PNG
    imgs = cell(n, 1);
    valid_idx = true(n, 1);
    for i = 1:n
        if ~isvalid(fig_handles(i))
            valid_idx(i) = false;
            continue;
        end
        tmp = [tempname '.png'];
        try
            exportgraphics(fig_handles(i), tmp, 'Resolution', dpi);
            imgs{i} = imread(tmp);
            delete(tmp);
        catch
            try
                print(fig_handles(i), tmp, '-dpng', ['-r' num2str(dpi)]);
                imgs{i} = imread(tmp);
                delete(tmp);
            catch
                valid_idx(i) = false;
            end
        end
    end
    imgs = imgs(valid_idx);
    n = numel(imgs);
    if n == 0
        fprintf('  Warning: no valid figures to combine.\n');
        return;
    end

    % Resize all to same height (for horizontal tiling) or same cell size (for grid)
    if n <= 3
        % Single row: resize to same height, tile horizontally
        max_h = max(cellfun(@(x) size(x,1), imgs));
        for i = 1:n
            [h, w, c] = size(imgs{i});
            if h < max_h
                imgs{i} = [imgs{i}; 255*ones(max_h - h, w, c, 'uint8')];
            end
        end
        combined = cat(2, imgs{:});
    else
        % Grid: 2 rows
        cols = ceil(n / 2);
        max_h = max(cellfun(@(x) size(x,1), imgs));
        max_w = max(cellfun(@(x) size(x,2), imgs));
        % Pad each to same size
        for i = 1:n
            [h, w, c] = size(imgs{i});
            padded = 255 * ones(max_h, max_w, c, 'uint8');
            padded(1:h, 1:w, :) = imgs{i};
            imgs{i} = padded;
        end
        % Pad to fill grid
        while numel(imgs) < 2 * cols
            imgs{end+1} = 255 * ones(max_h, max_w, 3, 'uint8');
        end
        row1 = cat(2, imgs{1:cols});
        row2 = cat(2, imgs{cols+1:2*cols});
        combined = cat(1, row1, row2);
    end

    imwrite(combined, filepath);
    % Close only still-valid figures
    valid_figs = fig_handles(isvalid(fig_handles));
    if ~isempty(valid_figs)
        close(valid_figs);
    end
    fprintf('  Saved combined figure: %s\n', filepath);
end