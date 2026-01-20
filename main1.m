%% main_mvpfcm1_fast.m

%% ========== 1) Load data (标准 格式) ==========
load('X.mat'); 
if exist('data','var'), X=data; else, error('No data var'); end
if exist('truelabel','var'), 
    if iscell(truelabel), y_raw=truelabel{1}; else, y_raw=truelabel; end
else, error('No label var'); 
end

[~, ~, ytrue] = unique(y_raw); 
c = numel(unique(ytrue));   
n_labels = length(ytrue);   
H = numel(X);           
%whos('-file', '3Sources.mat')
% 维度检查与转置 & Z-score
for h = 1:H
    [r, d] = size(X{h});
    if r ~= n_labels && d == n_labels, X{h} = X{h}'; end
    X{h} = zscore(double(X{h})); 
end
n = size(X{1}, 1);
fprintf('数据加载完成: %d 样本, %d 视图, %d 类.\n', n, H, c);

%% ========== 2) 准备并行计算环境 ==========
% 如果有并行工具箱，这会自动开启多核运行
poolobj = gcp('nocreate');
if isempty(poolobj)
    parpool; 
end

%% ========== 3) 构建参数网格 (Stage-1 Coarse) ==========
% 按照你的要求，R1 减少为 1
R1 = 1; 

q_coarse     = [1.3 1.8 2.5 4.0];        
ab_coarse    = 0.5:1.5:5.0;  % 稍微稀疏一点以加速            
alpha_coarse = 1.1:0.3:2.0;              
beta_coarse  = 1.1:0.3:2.0;              
ab_diff_max  = 2;

% --- 展平参数组合以便 parfor 并行 ---
paramGrid = [];
for q = q_coarse
    for a = ab_coarse
        for b = ab_coarse
            if abs(a-b) > ab_diff_max, continue; end
            for al = alpha_coarse
                for be = beta_coarse
                    paramGrid = [paramGrid; q, a, b, al, be]; %#ok<AGROW>
                end
            end
        end
    end
end
nParams = size(paramGrid, 1);
fprintf('Stage-1: 准备搜索 %d 组参数 (并行加速中...)\n', nParams);

%% ========== 4) Stage-1 并行搜索 ==========
results = zeros(nParams, 2); % [MeanACC, StdACC]

opts_base.maxIter   = 100;   % 搜索阶段减少最大迭代次数
opts_base.tol       = 1e-5;
opts_base.kmeansRep = 1;     % 【核心提速】只跑一次初始化

tic;
parfor i = 1:nParams
    p = paramGrid(i,:);
    loc_opts = opts_base;
    loc_opts.q = p(1); loc_opts.a = p(2); loc_opts.b = p(3);
    loc_opts.alpha = p(4); loc_opts.beta = p(5);
    
    % 在 parfor 中 R=1，循环被去掉，直接跑一次
    % 为了随机性，根据 i 设置种子
    rng(i, 'twister'); 
    
    [U, Ttyp, ~, ~, ~] = mvpfcm1_optimized(X, c, loc_opts);
    
    score = loc_opts.a*(U.^loc_opts.alpha) + loc_opts.b*(Ttyp.^loc_opts.beta);
    [~, yhat] = max(score, [], 2);
    
    % 计算 ACC
    acc = bestPermACC_fast(ytrue, yhat, c);
    results(i,:) = [acc, 0]; % R=1 时 std=0
end
t1 = toc;
fprintf('Stage-1 完成, 耗时 %.1f 秒.\n', t1);

% 整理结果
[~, sortIdx] = sort(results(:,1), 'descend');
topK = 10; % 取前10个最好的去细搜
topParams = paramGrid(sortIdx(1:min(topK, nParams)), :);

%% ========== 5) Stage-2 Refined Search (串行或并行均可) ==========
% 这里直接选最好的一个参数进行 Stage-6 的多次验证，跳过复杂的细搜以极速出结果
% 如果你想细搜，可以把这里逻辑恢复，但通常 Stage-1 足够定范围

best_p = topParams(1,:);
fprintf('\n选定最佳粗搜参数: q=%.2f, a=%.1f, b=%.1f, alpha=%.1f, beta=%.1f (ACC=%.4f)\n', ...
    best_p(1), best_p(2), best_p(3), best_p(4), best_p(5), results(sortIdx(1),1));

%% ========== 6) Re-run BEST (Final Check) ==========
% 这里我们跑多次(R=10)来获取方差，保证结果可信
K = 10;
final_opts = opts_base;
final_opts.kmeansRep = 1; % 如果还慢，这里保持1；如果想要更稳，设为5
final_opts.maxIter   = 200;
final_opts.q = best_p(1); final_opts.a = best_p(2); final_opts.b = best_p(3);
final_opts.alpha = best_p(4); final_opts.beta = best_p(5);

accs = zeros(K,1);
nmis = zeros(K,1);
ris  = zeros(K,1);

fprintf('正在进行最终 %d 次重复验证...\n', K);
for k = 1:K
    rng(1000 + k, 'twister');
    [U, Ttyp, ~, ~, ~] = mvpfcm1_optimized(X, c, final_opts);
    
    score = final_opts.a*(U.^final_opts.alpha) + final_opts.b*(Ttyp.^final_opts.beta);
    [~, yhat] = max(score, [], 2);
    
    accs(k) = bestPermACC_fast(ytrue, yhat, c);
    nmis(k) = NMI_fast(ytrue, yhat);
    ris(k)  = RI_fast(ytrue, yhat);
end

% 简单的统计
fprintf('\n=== FINAL RESULTS ===\n');
fprintf('ACC = %.4f ± %.4f\n', mean(accs), std(accs));
fprintf('NMI = %.4f ± %.4f\n', mean(nmis), std(nmis));
fprintf('RI  = %.4f ± %.4f\n', mean(ris), std(ris));


%% =============================================================
%  核心算法函数：MVPFCM1 (经过数学加速，逻辑未变)
% =============================================================
function [U,T,V,w,info] = mvpfcm1_optimized(X, c, opts)
    H = numel(X);
    n = size(X{1},1);
    % 读取参数
    alpha=opts.alpha; beta=opts.beta; a=opts.a; b=opts.b; q=opts.q;
    eta = ones(1,c); % 简化 eta
    maxIter = opts.maxIter; 
    tol = opts.tol;
    epsD = 1e-12;

    % --- 预计算 X^2 (数学加速: 避免在循环里重复算) ---
    X_sq = cell(H,1);
    for h=1:H, X_sq{h} = sum(X{h}.^2, 2); end

    % --- 初始化 (Kmeans reps=1) ---
    V = cell(H,1);
    % 这里的 opts.kmeansRep 控制是否多跑，Stage1我们设为1了
    reps = opts.kmeansRep; 
    
    % View 1 初始化
    [idx0, V{1}] = kmeans(X{1}, c, 'Replicates', reps, 'MaxIter', 100, 'Display','off');
    % 其他 View
    for h = 2:H
        [~, V{h}] = kmeans(X{h}, c, 'Replicates', reps, 'MaxIter', 100, 'Display','off');
    end

    U = zeros(n,c);
    U(sub2ind([n,c], (1:n)', idx0)) = 1; 
    T = U; 
    w = ones(1,H) / H;

    info.obj = zeros(maxIter,1);
    
    % --- 主循环 ---
    for it = 1:maxIter
        dist2 = cell(H,1);
        G = epsD * ones(n,c);
        
        % 1. 计算距离 G (使用预计算的 X_sq 加速)
        for h = 1:H
            % dist = x^2 + v^2 - 2xv
            V_sq = sum(V{h}.^2, 2)'; % 1xc
            D = bsxfun(@plus, X_sq{h}, V_sq) - 2 * (X{h} * V{h}');
            D = max(D, 0);
            dist2{h} = D;
            G = G + (w(h)^q) * D;
        end
        
        % 2. Update U (Eq derived from obj)
        tmp  = G.^(-1/(alpha-1));
        Unew = bsxfun(@rdivide, tmp, sum(tmp,2) + epsD);
        
        % 3. Update T (Eq derived from obj)
        % ratio = b*G / eta
        ratio = (b * G); % eta=1 ignored
        Tnew  = 1 ./ (1 + ratio.^(1/(beta-1)));
        
        % 4. Update V
        Coeff = a*(Unew.^alpha) + b*(Tnew.^beta); % n x c
        sumCoeff = sum(Coeff, 1)' + epsD;          % c x 1
        for h = 1:H
            V{h} = (Coeff' * X{h}) ./ sumCoeff;
        end
        
        % 5. Update w
        A_val = zeros(1,H);
        for h = 1:H
            A_val(h) = sum(sum(Coeff .* dist2{h}));
        end
        A_val = max(A_val, epsD);
        wnew = A_val.^(-1/(q-1));
        wnew = wnew / (sum(wnew) + epsD);
        
        % Obj check
        J1 = sum((wnew.^q) .* A_val);
        J2 = sum(sum((1 - Tnew).^beta)); % eta=1
        info.obj(it) = J1 + J2;
        
        if it > 1 && abs(info.obj(it)-info.obj(it-1))/info.obj(it-1) < tol
            break;
        end
        U = Unew; T = Tnew; w = wnew;
    end
end

%% =============================================================
%  辅助函数 (向量化加速版)
% =============================================================

function acc = bestPermACC_fast(gt, pred, c)
    % 匈牙利算法匹配，速度最快且准
    C = accumarray([gt(:), pred(:)], 1, [c, c]);
    costMat = max(C(:)) - C;
    % 如果没有 matchpairs (2015a前), 请改用贪婪法
    assignment = matchpairs(costMat, 1e9); 
    correct = sum(C(sub2ind(size(C), assignment(:,1), assignment(:,2))));
    acc = correct / numel(gt);
end

function val = RI_fast(gt, pred)
    % 向量化计算 RI，极速
    n = numel(gt);
    % 关系矩阵 (1600x1600 logical matrix, ~2.5MB内存, 很快)
    MatGT   = bsxfun(@eq, gt(:), gt(:)');
    MatPred = bsxfun(@eq, pred(:), pred(:)');
    % 对角线减掉(自己对比自己)
    agree = sum(sum(MatGT == MatPred)) - n;
    val = (agree / 2) / (n*(n-1)/2);
end

function val = NMI_fast(gt, pred)
    % NMI_fast: 计算归一化互信息
    % 修复版：使用稳健的双重循环，避免 sub2ind 索引越界错误
    
    gt = gt(:); pred = pred(:); 
    n = numel(gt);
    
    % 1. 快速构建混淆矩阵
    % accumarray 比循环快得多
    C = accumarray([gt, pred], 1); 
    
    % 2. 计算概率分布
    Pij = C / n;          % 联合概率
    Pi  = sum(Pij, 2);    % 真实标签边缘概率 (行)
    Pj  = sum(Pij, 1);    % 预测标签边缘概率 (列)
    
    % 3. 计算互信息 (MI)
    % 对于 100x100 矩阵，双重循环在 MATLAB 中是瞬间完成的
    MI = 0;
    [rows, cols] = size(Pij);
    
    for i = 1:rows
        if Pi(i) == 0, continue; end % 忽略空类
        for j = 1:cols
            if Pj(j) == 0, continue; end % 忽略空类
            if Pij(i,j) > 0
                % MI 公式
                log_term = log(Pij(i,j) / (Pi(i) * Pj(j) + eps));
                MI = MI + Pij(i,j) * log_term;
            end
        end
    end
    
    % 4. 计算熵 (Entropy)
    Hg = -sum(Pi .* log(Pi + eps));
    Hp = -sum(Pj .* log(Pj + eps));
    
    % 5. 归一化
    val = MI / sqrt(Hg * Hp + eps);
end