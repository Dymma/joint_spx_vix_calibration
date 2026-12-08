function launch_recipe_batch(nShards, maxIter)
%LAUNCH_RECIPE_BATCH  Start the all-dates recipe batch as DETACHED processes.
%
%   launch_recipe_batch          % 4 shards, 180 sweeps (defaults)
%   launch_recipe_batch(3, 150)  % custom
%
% Spawns nShards headless MATLAB workers with nohup, so they survive closing
% this MATLAB, losing internet, or quitting any other application. Only a
% shutdown/logout kills them -- and the batch is resumable: just call
% launch_recipe_batch again and finished dates are skipped.
%
% Monitor:  check_recipe_batch          (from MATLAB)
% Stop:     system('pkill -f batch_run_recipe.m')
% Logs:     exps/batch_recipe/logs/shard<k>.log

    if nargin < 1 || isempty(nShards), nShards = 4; end
    if nargin < 2 || isempty(maxIter), maxIter = 180; end

    repo = fileparts(mfilename('fullpath'));

    % Guard against double-launch (racing shards would duplicate work).
    [rc, out] = system('pgrep -f "batch_run_recipe.m" | wc -l');
    if rc == 0 && str2double(strtrim(out)) > 0
        error(['Batch workers already running (%s process(es)). ' ...
               'Stop them first with  pkill -f batch_run_recipe.m'], strtrim(out));
    end

    logdir = fullfile(repo, 'exps', 'batch_recipe', 'logs');
    if ~exist(logdir, 'dir'), mkdir(logdir); end
    mbin = fullfile(matlabroot, 'bin', 'matlab');

    for k = 1:nShards
        logf = fullfile(logdir, sprintf('shard%d.log', k));
        cmd = sprintf(['nohup env SHARD=%d/%d MAX_ITER=%d "%s" -nodisplay -nosplash ' ...
            '-batch "cd(''%s''); run(''batch_run_recipe.m'')" >> "%s" 2>&1 &'], ...
            k, nShards, maxIter, mbin, repo, logf);
        system(cmd);
        fprintf('shard %d/%d launched (log: %s)\n', k, nShards, logf);
    end

    % Keep the machine from idle-sleeping for 36 h (display may still sleep;
    % closing a laptop lid still sleeps the machine).
    system('nohup caffeinate -i -t 129600 > /dev/null 2>&1 &');
    fprintf('sleep guard active for 36 h (caffeinate).\n');
    fprintf(['\nWorkers are detached: you may close MATLAB and go offline.\n' ...
             'Progress: check_recipe_batch   |   Stop: pkill -f batch_run_recipe.m\n' ...
             'After completion, merge with: collect_recipe_results\n']);
end
