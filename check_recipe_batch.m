% CHECK_RECIPE_BATCH  Progress report for the detached recipe batch.
% Run from MATLAB at any time: completed count, errors, workers alive, ETA.
out_root = fullfile('exps', 'batch_recipe');
rows = dir(fullfile(out_root, '*', 'row.csv'));
errs = dir(fullfile(out_root, '*', 'error.txt'));
[~, np] = system('pgrep -f "batch_run_recipe.m" | wc -l');
np = str2double(strtrim(np));

n_total = 220;
n_done = numel(rows);
fprintf('completed: %d / %d   errors: %d   workers alive: %d\n', n_done, n_total, numel(errs), np);

if ~isempty(rows)
    [~, idx] = sort([rows.datenum], 'descend');
    fprintf('newest:\n');
    for i = idx(1:min(5, numel(idx)))
        [~, d] = fileparts(rows(i).folder);
        fprintf('  %s   %s\n', d, datestr(rows(i).datenum, 'dd-mmm HH:MM'));
    end
    % Throughput over the last 10 completions -> ETA.
    if numel(rows) >= 10 && np > 0
        dn = sort([rows.datenum], 'descend');
        rate = 9 / ((dn(1) - dn(10)) * 24);            % dates per hour, recent
        eta_h = (n_total - n_done) / max(rate, 1e-6);
        fprintf('recent throughput: %.1f dates/hour -> ETA ~ %.0f h\n', rate, eta_h);
    end
end
if np == 0 && n_done < n_total
    fprintf('No workers running. Resume with:  launch_recipe_batch\n');
end
