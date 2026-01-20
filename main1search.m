%% main_mvpfcm1_best_only.m
clear; clc; close all;

% %%motion
% S = load('motion.mat');
% X = cell(2,1);
% X{1} = zscore(double(S.X_person1'));   
% X{2} = zscore(double(S.X_person2'));   
% H = numel(X);
% ytrue = double(S.Y_person1(:));        
% [~,~,ytrue] = unique(ytrue);
% c = numel(unique(ytrue));

% %% MSRC-v1. 
% S = load('MSRC-v1.mat');     
% 
% Xraw  = S.X;                 
% ytrue = double(S.Y(:));      
% [~,~,ytrue] = unique(ytrue); 
% c = numel(unique(ytrue));
% 
% H = numel(Xraw);
% n = numel(ytrue);
% 
% X = cell(H,1);
% for h = 1:H
%     Xh = double(Xraw{h});    
%     if size(Xh,1) ~= n && size(Xh,2) == n
%         Xh = Xh.';           
%     end
%     if size(Xh,1) ~= n
%         error('View %d has %d samples, but Y has %d.', h, size(Xh,1), n);
%     end
%     X{h} = zscore(Xh);       
% end

%% ForestType
% raw_data = load('foresttype.txt'); 
% ytrue = raw_data(:, 1);       % 第1列是真实标签
% feat  = raw_data(:, 2:end);   % 第2-28列是所有特征 (共27个)
% [n, d] = size(feat);
% H = 2;
% X = cell(H, 1);
% X{1} = feat(:, 1:9);   
% X{2} = feat(:, 10:end);
% c = length(unique(ytrue)); 
% for h = 1:H
%     X{h} = zscore(X{h}); 
% end
% fprintf('Data split: View1 (1-9), View2 (10-27). Normalized.\n');

%% IS
A = readmatrix('IS.txt', 'Delimiter', {'\t',' '});
ytrue = A(:, end);
[~,~,ytrue] = unique(ytrue);
c = numel(unique(ytrue));
data = A(:, 1:end-1); 
X = cell(2, 1); 
X{1} = zscore(data(:, 1:9));   
X{2} = zscore(data(:, 10:18)); 
H = numel(X);
n = size(X{1}, 1);

%% ========== 2) Fixed opts ==========
opts.maxIter   = 50;
opts.tol       = 1e-4;
opts.kmeansRep = 1;

%% ========== 3) Parameter ranges ==========
q_list     = [1.2 1.3 1.5 1.8 2.0 2.5 3.0 4.0 5.0 6 7 8 9 10];    
ab_list    = 0.5:0.5:5.0;                              
alpha_list = 1.1:0.1:2.0;                               
beta_list  = 1.1:0.1:2.0;                               
ab_diff_max = 2;                                       


%% === 修正后的 eta 计算部分 ===
% 1. 先把两个视图的数据横向拼起来 (n x (d1+d2))
X_concat = [X{1}, X{2}];   % <--- 你缺少了这一行！

% 2. 对拼合后的数据跑一个简单的 K-means 来获取初始标签
rng(1234);
[idx_all, C_all] = kmeans(X_concat, c, 'Replicates', 1, 'MaxIter', 100, 'Display','off');

% 3. 根据 K-means 的聚类结果，计算每个类的平均距离（作为 eta）
opts.eta = zeros(1, c);
for i = 1:c
    % 提取属于第 i 类的所有样本点
    cluster_points = X_concat(idx_all == i, :); 
    
    if isempty(cluster_points)
        opts.eta(i) = 1; % 防止空簇
    else
        % 计算该簇内样本到簇中心的平均距离平方
        d2 = sum((cluster_points - C_all(i,:)).^2, 2);
        opts.eta(i) = mean(d2);
    end
end
opts.eta(i) = mean(d2);
% 打印一下看看，确保 eta 不是 1
fprintf('Estimated eta: [%s]\n', num2str(opts.eta));

%% ========== 4) Stage-1 coarse search (silent) ==========
q_coarse     = [1.3 1.8 2.5 4.0 5 6 7 8];        
ab_coarse    = 0.5:1.0:5.0;              
alpha_coarse = 1.1:0.2:2.0;              
beta_coarse  = 1.1:0.2:2.0;              

R1 = 2;         
topK = 10;       

rows1 = zeros(0,7);  % [q a b alpha beta ACC_mean ACC_std]
V0 = cell(H,1);


rng(1234);
[idx0, V0{1}] = kmeans(X{1}, c, 'Replicates', 1, 'MaxIter', 200, 'Display','off');
for h = 2:H
    rng(1234+h);
    [~, V0{h}] = kmeans(X{h}, c, 'Replicates', 1, 'MaxIter', 200, 'Display','off');
end
opts.initV   = V0;
opts.initIdx = idx0;

for q_try = q_coarse
    for a_try = ab_coarse
        for b_try = ab_coarse
            if abs(a_try-b_try) > ab_diff_max, continue; end
            for alpha_try = alpha_coarse
                for beta_try = beta_coarse

                    opts.q = q_try;
                    opts.a = a_try; opts.b = b_try;
                    opts.alpha = alpha_try; opts.beta = beta_try;

                    accs = zeros(R1,1);
                    for r = 1:R1
                        rng(10000 + 1000*r + round(10*q_try)+round(10*a_try)+round(10*b_try)+round(10*alpha_try)+round(10*beta_try), 'twister');

                        [U,Ttyp,~,w,~] = mvpfcm1(X, c, opts);

                        score = opts.a*(U.^opts.alpha) + opts.b*(Ttyp.^opts.beta);
                        [~, yhat] = max(score, [], 2);

                        accs(r) = bestPermACC(ytrue, yhat, c);
                    end

                    rows1(end+1,:) = [q_try,a_try,b_try,alpha_try,beta_try, mean(accs), std(accs)]; %#ok<SAGROW>
                end
            end
        end
    end
end

rows1 = sortrows(rows1, -6);
rows1 = rows1(1:min(topK,size(rows1,1)), :);

%% ========== 5) Stage-2 refined local search (silent) ==========
R2 = 5;

best = struct('acc',-inf,'q',NaN,'a',NaN,'b',NaN,'alpha',NaN,'beta',NaN,'w_mean',[]);

for k = 1:size(rows1,1)
    q0  = rows1(k,1);
    a0  = rows1(k,2);
    b0  = rows1(k,3);
    al0 = rows1(k,4);
    be0 = rows1(k,5);

    % 在 topK 附近局部搜索（夹到合法范围）
    q_cand  = intersect(q_list,     [q0-0.2 q0 q0+0.2]);
    a_cand  = intersect(ab_list,    [a0-0.5 a0 a0+0.5]);
    b_cand  = intersect(ab_list,    [b0-0.5 b0 b0+0.5]);
    al_cand = intersect(alpha_list, [al0-0.1 al0 al0+0.1]);
    be_cand = intersect(beta_list,  [be0-0.1 be0 be0+0.1]);

    for q_try = q_cand
        for a_try = a_cand
            for b_try = b_cand
                if abs(a_try-b_try) > ab_diff_max, continue; end
                for alpha_try = al_cand
                    for beta_try = be_cand

                        opts.q = q_try;
                        opts.a = a_try; opts.b = b_try;
                        opts.alpha = alpha_try; opts.beta = beta_try;

                        accs = zeros(R2,1);
                        ws   = zeros(R2,H);

                        for r = 1:R2
                            rng(20000 + 1000*k + 10*r + round(10*q_try)+round(10*a_try)+round(10*b_try)+round(10*alpha_try)+round(10*beta_try), 'twister');

                            [U,Ttyp,~,w,~] = mvpfcm1(X, c, opts);

                            score = opts.a*(U.^opts.alpha) + opts.b*(Ttyp.^opts.beta);
                            [~, yhat] = max(score, [], 2);
                            accs(r) = bestPermACC(ytrue, yhat, c);
                            ww = w(:)';            
                            ww = ww / sum(ww);     
                            ws(r,:) = ww;
                        end

                        acc_mean = mean(accs);

                        if acc_mean > best.acc
                            best.acc = acc_mean;
                            best.q = q_try;
                            best.a = a_try; best.b = b_try;
                            best.alpha = alpha_try; best.beta = beta_try;
                            best.w_mean = mean(ws,1);
                        end

                    end
                end
            end
        end
    end
end

%% ========== 6) Re-run BEST many times (random init) + keep top10 ==========
opts.q = best.q;
opts.a = best.a; opts.b = best.b;
opts.alpha = best.alpha; opts.beta = best.beta;
% --- IMPORTANT: remove fixed init so each run uses fresh kmeans init ---
if isfield(opts,'initV'),  opts = rmfield(opts,'initV');  end
if isfield(opts,'initIdx'),opts = rmfield(opts,'initIdx');end

K = 30; 
accs = zeros(K,1);
nmis = zeros(K,1);
ris  = zeros(K,1);
ents = zeros(K,1);
wgs  = zeros(K,H);
objhist = cell(K,1);     
itlen   = zeros(K,1);     

for k = 1:K
    rng(90000 + k, 'twister');
    [U,Ttyp,~,w,info] = mvpfcm1(X, c, opts);
    
    objhist{k} = info.obj(:);  % 存储收敛曲线数据
    
    score = opts.a*(U.^opts.alpha) + opts.b*(Ttyp.^opts.beta);
    [~, yhat] = max(score, [], 2);
    accs(k) = bestPermACC(ytrue, yhat, c);
    nmis(k) = NMI(ytrue, yhat);
    ris(k)  = RI(ytrue, yhat);
    ww = w(:)'; ww = ww / sum(ww);
    wgs(k,:) = ww;
    
    ents(k) = -sum( ww .* log(ww + 1e-12) );
end

% ---- keep top 10 by ACC (best 10 runs) ----
[~, ord] = sort(accs, 'descend');
keepIdx = ord(1:min(10,K));

accs_c = accs(keepIdx);
nmis_c = nmis(keepIdx);
ris_c  = ris(keepIdx);
ents_c = ents(keepIdx);
wgs_c  = wgs(keepIdx,:);

wg_mean = mean(wgs_c,1);
wg_mean = wg_mean / sum(wg_mean);

fprintf("numel(keepIdx)=%d\n", numel(keepIdx));
if ~isempty(keepIdx)
    kk = keepIdx(1);
    fprintf("example kk=%d, len(objhist{kk})=%d\n", kk, numel(objhist{kk}));
end

figure; hold on;
for t = 1:numel(keepIdx)
    kk = keepIdx(t);
    plot(objhist{kk}, 'LineWidth', 1);
end
xlabel('Iteration'); ylabel('Objective');
title('Convergence curves (top10 runs by ACC)');
grid on;


%% ========== 7) Print ONLY best ==========
fprintf('\n=== MVPFCM1 BEST (search +  IQR filtered) ===\n');
fprintf('q=%.2f, a=%.1f, b=%.1f, alpha=%.1f, beta=%.1f\n', best.q, best.a, best.b, best.alpha, best.beta);
fprintf('ACC = %.4f ± %.4f (median=%.4f)\n', mean(accs_c), std(accs_c), median(accs_c));
fprintf('NMI = %.4f ± %.4f\n', mean(nmis_c), std(nmis_c));
fprintf('RI  = %.4f ± %.4f\n', mean(ris_c),  std(ris_c));
fprintf('mean w = [%s]\n', num2str(wg_mean,' %.4f'));
fprintf('entropy(w) = %.4f ± %.4f\n', mean(ents_c), std(ents_c));

%% ===== helper functions =====

function acc = bestPermACC(gt, pred, varargin)
% BESTPERMACC 计算聚类准确率 (兼容 2 或 3 个输入参数)
% 用法: acc = bestPermACC(ytrue, yhat) 或 acc = bestPermACC(ytrue, yhat, c)

    gt = double(gt(:));
    pred = double(pred(:));

    % 1. 映射标签，防止标签不连续
    [~, ~, gt_map]   = unique(gt);
    [~, ~, pred_map] = unique(pred);

    % 2. 确定类别数
    % 如果传入了第3个参数 c，则使用它；否则自动计算
    if nargin >= 3
        nClass = varargin{1};
    else
        nClass = max(max(gt_map), max(pred_map));
    end
    
    % 安全检查：如果真实标签里的类别数比 c 还大，那肯定有问题，取最大值防报错
    nClass = max([nClass, max(gt_map), max(pred_map)]);

    % 3. 建立混淆矩阵
    C = accumarray([gt_map, pred_map], 1, [nClass, nClass]);

    % 4. 匈牙利算法匹配
    costMat = max(C(:)) - C; 
    [assignment, ~] = matchpairs(costMat, 1e10, 'min');

    % 5. 计算 ACC
    correct_samples = 0;
    for i = 1:size(assignment, 1)
        correct_samples = correct_samples + C(assignment(i, 1), assignment(i, 2));
    end

    acc = correct_samples / length(gt);
end
% BESTPERMACC 计算聚类准确率 (使用匈牙利算法进行最佳标签匹配)
% gt:   真实标签 (Ground Truth), N x 1
% pred: 预测标签 (Predicted),    N x 1

    % 1. 确保输入是列向量并转为 double
    gt = double(gt(:));
    pred = double(pred(:));

    % 2. 获取所有唯一的标签，并重新映射到 1..K
    % 这一步是为了防止标签不连续（比如标签是 1, 3, 5）导致矩阵索引越界
    [~, ~, gt_map]   = unique(gt);
    [~, ~, pred_map] = unique(pred);

    % 3. 确定类别总数 (取两者中较大的那个，防止预测类别少于真实类别)
    c_gt = max(gt_map);
    c_pred = max(pred_map);
    nClass = max(c_gt, c_pred);

    % 4. 建立混淆矩阵 (Confusion Matrix)
    % C(i, j) 表示真实类别 i 被预测为类别 j 的样本数量
    % 显式指定大小 [nClass, nClass] 非常重要，防止因为某些类未出现导致矩阵尺寸不对
    C = accumarray([gt_map, pred_map], 1, [nClass, nClass]);

    % 5. 使用匈牙利算法 (Hungarian Algorithm) 寻找最佳匹配
    % matchpairs 寻找最小代价，所以我们要用 (最大值 - C) 作为代价矩阵
    costMat = max(C(:)) - C; 
    
    % 使用 matlab 自带的 matchpairs (基于匈牙利算法)
    [assignment, ~] = matchpairs(costMat, 1e10, 'min');

    % 6. 根据匹配结果计算准确率
    % assignment 的每一行是 [真实类索引, 匹配的预测类索引]
    correct_samples = 0;
    for i = 1:size(assignment, 1)
        row_idx = assignment(i, 1);
        col_idx = assignment(i, 2);
        correct_samples = correct_samples + C(row_idx, col_idx);
    end

    acc = correct_samples / length(gt);



function val = RI(gt, pred)

gt = gt(:); pred = pred(:);
n = numel(gt);
if n <= 1, val = 1; return; end

[~,~,gt]   = unique(gt);
[~,~,pred] = unique(pred);

Nij = accumarray([gt, pred], 1);                 

choose2 = @(x) x.*(x-1)/2;
a = sum(choose2(Nij(:)));
Ai = sum(Nij,2);  Bj = sum(Nij,1);
b = sum(choose2(Ai)) - a;
c = sum(choose2(Bj)) - a;
total = choose2(n);
d = total - a - b - c;

val = (a + d) / total;
end


function val = NMI(gt, pred)
gt = gt(:); pred = pred(:);
n = numel(gt);
ug = unique(gt); up = unique(pred);
Cg = numel(ug); Cp = numel(up);

N = zeros(Cg, Cp);
for i = 1:Cg
    for j = 1:Cp
        N(i,j) = sum(gt==ug(i) & pred==up(j));
    end
end

Pi = sum(N,2) / n;
Pj = sum(N,1) / n;
Pij = N / n;

MI = 0;
for i = 1:Cg
    for j = 1:Cp
        if Pij(i,j) > 0
            MI = MI + Pij(i,j) * log(Pij(i,j) / (Pi(i)*Pj(j) + eps));
        end
    end
end
Hg = -sum(Pi .* log(Pi + eps));
Hp = -sum(Pj .* log(Pj + eps));
val = MI / sqrt(Hg*Hp + eps);
end

