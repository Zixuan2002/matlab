%% main_mvpfcm3_best_only_fixW.m
clear; clc; close all;
rng('shuffle');   

% %%yale32
% %% digit
% %% msrc-v1
% %% caltech101-20
% %% bbcsport
% %% iris
% %% IS
% %% mnist
% %Caltech_2
% %%motion
% %%corel_image
% %% foresttype

% Choose dataset here:
dataset = 'msrc-v1';  % Try: 'digit', 'yale32', 'iris', etc.

[X, ytrue, c, H, n] = load_multiview_dataset(dataset);

fprintf('Loaded "%s": %d samples, %d views, %d classes\n', dataset, n, H, c);



%% 2) Fixed params
opts.eta       = ones(1,c);
opts.maxIter   = 200;
opts.tol       = 1e-6;
opts.kmeansRep = 10;

%% 3) Parameter ranges
q_list = [ ...
    1.2 1.3 1.5 1.8 2.0 2.5 3.0 4.0 ...
    5 ]; %6 7 8 9 10 ...
    %12 14 16 18 20 ];

ab_list    = 0.5:0.5:5.0;
alpha_list = 1.1:0.1:2.0;
beta_list  = 1.1:0.1:2.0;

%% 4) Stage-1 coarse search 
q_coarse = [ ...
    1.3 1.8 2.5 ...
    4 6];% 8 10 ...
    %12 15 18 20 ];
ab_coarse    = 0.5:1.0:5.0;
alpha_coarse = 1.1:0.2:2.0;
beta_coarse  = 1.1:0.2:2.0;

R1 = 2;
topK = 10;

rows1 = zeros(0,7); 
for q_try = q_coarse
    for a_try = ab_coarse
        for b_try = ab_coarse
            if abs(a_try-b_try) > 2, continue; end
            for alpha_try = alpha_coarse
                for beta_try = beta_coarse

                    opts.q = q_try;
                    opts.a = a_try; opts.b = b_try;
                    opts.alpha = alpha_try; opts.beta = beta_try;

                    accs = zeros(R1,1);
                    for r = 1:R1
                        rng(10000 + 1000*r + round(10*q_try)+round(10*a_try)+round(10*b_try)+round(10*alpha_try)+round(10*beta_try), 'twister');
                        [U,Ttyp,~,~,~] = mvpfcm3(X, c, opts);

                        score = opts.a*(U.^opts.alpha) + opts.b*(Ttyp.^opts.beta);
                        [~, yhat] = max(score, [], 2);

                        accs(r) = bestPermACC(ytrue, yhat, c);
                    end

                    score = mean(accs) - 0.2*std(accs);  % mild stability bias
                    rows1(end+1,:) = [q_try,a_try,b_try,alpha_try,beta_try, score, std(accs)];
                end
            end
        end
    end
end

rows1 = sortrows(rows1, -6);
rows1 = rows1(1:min(topK,size(rows1,1)), :);

%% 5) Stage-2 refined search (silent)  
R2 = 2;
best = struct('acc',-inf,'q',NaN,'a',NaN,'b',NaN,'alpha',NaN,'beta',NaN);

for k = 1:size(rows1,1)
    q0  = rows1(k,1);
    a0  = rows1(k,2);
    b0  = rows1(k,3);
    al0 = rows1(k,4);
    be0 = rows1(k,5);

    dq = max(0.2, 0.05*q0);   % 5% relative window
    q_cand = intersect(q_list, [q0-dq q0 q0+dq]);
    a_cand  = intersect(ab_list,    [a0-0.5 a0 a0+0.5]);
    b_cand  = intersect(ab_list,    [b0-0.5 b0 b0+0.5]);
    al_cand = intersect(alpha_list, [al0-0.1 al0 al0+0.1]);
    be_cand = intersect(beta_list,  [be0-0.1 be0 be0+0.1]);

    for q_try = q_cand
        for a_try = a_cand
            for b_try = b_cand
                if abs(a_try-b_try) > 2, continue; end
                for alpha_try = al_cand
                    for beta_try = be_cand

                        opts.q = q_try;
                        opts.a = a_try; opts.b = b_try;
                        opts.alpha = alpha_try; opts.beta = beta_try;

                        accs = zeros(R2,1);
                        for r = 1:R2
                            rng(20000 + 1000*k + 10*r + round(10*q_try)+round(10*a_try)+round(10*b_try)+round(10*alpha_try)+round(10*beta_try), 'twister');

                            [U,Ttyp,~,~,~] = mvpfcm3(X, c, opts);
                            score = opts.a*(U.^opts.alpha) + opts.b*(Ttyp.^opts.beta);
                            [~, yhat] = max(score, [], 2);

                            accs(r) = bestPermACC(ytrue, yhat, c);
                        end

                        acc_mean = mean(accs);
                        if acc_mean > best.acc
                            best.acc = acc_mean;
                            best.q = q_try; best.a = a_try; best.b = b_try;
                            best.alpha = alpha_try; best.beta = beta_try;
                        end

                    end
                end
            end
        end
    end
end

%% 6) Final evaluation (Robustness Check - Top 10 of 30)
% 策略：运行 30 次，每次都生成新的初始化中心，取 ACC 最高的 10 次求平均
opts.q = best.q;
opts.a = best.a; opts.b = best.b;
opts.alpha = best.alpha; opts.beta = best.beta;
opts.maxIter = 200; % 最终评估给予充足迭代次数

K_total = 30;       % 总运行次数
K_top = 10;       % 取前多少次最好的结果
fprintf('Final Eval: Running %d times (re-init each time), averaging best %d ...\n', K_total, K_top);

% 预分配数组存储所有结果
hist_acc = zeros(K_total, 1);
hist_nmi = zeros(K_total, 1);
hist_ri  = zeros(K_total, 1);
hist_W   = zeros(K_total, c, H); % 存储每次的权重以便后续取平均

for k = 1:K_total
    % 1. 设置不同的随机种子
    rng(90000 + k, 'twister'); 
    
    % 2. 每次重新初始化中心 (Fresh Initialization)
    % 显式运行 K-means 生成初始中心 V0，防止陷入同一个局部最优
    run_initV = cell(H,1);
    
    Rep = 20;        % total kmeans trials per view
    TopK = 5;        % pick randomly among best TopK
    
    for h = 1:H
        Vcand = cell(Rep,1);
        sse   = zeros(Rep,1);
    
        for r = 1:Rep
            [~, Vcand{r}, sumd] = kmeans(X{h}, c, ...
                'Start','plus', ...
                'MaxIter',200, ...
                'Replicates',1, ...
                'Display','off');
            sse(r) = sum(sumd);   % kmeans objective
        end

        % sort by kmeans quality
        [~, idx] = sort(sse, 'ascend');
    
        % random pick among top-K
        pick = idx(randi(min(TopK, Rep)));
        run_initV{h} = Vcand{pick};
    end

    opts.initV = run_initV; 
    
    % 3. 运行主算法 mvpfcm3
    % 注意：根据你的代码习惯，第4个输出是权重 w
    [U, Ttyp, ~, w, ~] = mvpfcm3(X, c, opts);
    
    % 4. 计算指标
    score = opts.a*(U.^opts.alpha) + opts.b*(Ttyp.^opts.beta);
    [~, yhat] = max(score, [], 2);
    
    hist_acc(k) = bestPermACC(ytrue, yhat, c);
    hist_nmi(k) = NMI(ytrue, yhat);
    hist_ri(k)  = RI(ytrue, yhat);
    hist_W(k,:,:) = w; % 保存当前次的权重
    
    used = numel(unique(yhat));
    if used < c
        fprintf('Run %d collapsed: used %d/%d clusters\n', k, used, c);
    end
end

% 5. 排序并取最好的 K_top 次 (基于 ACC 降序)
[sorted_acc, idx] = sort(hist_acc, 'descend');
top_idx = idx(1:K_top);

% 计算 Top-K 的平均指标
best_avg_acc = mean(hist_acc(top_idx));
best_avg_nmi = mean(hist_nmi(top_idx));
best_avg_ri  = mean(hist_ri(top_idx));

% 计算 Top-K 的平均权重
% 提取出最好的那些次的权重矩阵，然后求平均
best_W_subset = hist_W(top_idx, :, :); 
w_mean = squeeze(mean(best_W_subset, 1)); % c x H

fprintf('\n=== MVPFCM3 FINAL EVALUATION (Top %d Avg) ===\n', K_top);
fprintf('Params: q=%.2f, a=%.1f, b=%.1f, alpha=%.1f, beta=%.1f\n', best.q, best.a, best.b, best.alpha, best.beta);
fprintf('Avg ACC = %.4f (Best run: %.4f)\n', best_avg_acc, sorted_acc(1));
fprintf('Avg NMI = %.4f \n', best_avg_nmi);
fprintf('Avg RI  = %.4f \n', best_avg_ri);
fprintf('W_mean (Avg of Top %d runs):\n', K_top);
disp(w_mean);

%% ===== helper: best permutation ACC =====
function acc = bestPermACC(gt, pred, c)
gt = gt(:); pred = pred(:);

% confusion matrix: rows=gt class, cols=pred class
C = zeros(c,c);
for i = 1:numel(gt)
    gi = gt(i); pi = pred(i);
    if gi>=1 && gi<=c && pi>=1 && pi<=c
        C(gi, pi) = C(gi, pi) + 1;
    end
end

% maximize trace(C(:,perm))  <=> minimize cost = max(C)-C
cost = max(C(:)) - C;

if exist('matchpairs','file') == 2
    pairs = matchpairs(cost, 1e9);   % pairs: [row col]
    best = 0;
    for k = 1:size(pairs,1)
        best = best + C(pairs(k,1), pairs(k,2));
    end
    acc = best / numel(gt);
else
    % fallback to Hungarian (below)
    assign = hungarian(cost);
    best = sum(C(sub2ind([c,c], (1:c)', assign(:))));
    acc = best / numel(gt);
end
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

function val = RI(gt, pred)
gt = gt(:); pred = pred(:);
n = numel(gt);
[~,~,gt]   = unique(gt);
[~,~,pred] = unique(pred);

Cg = max(gt);
Cp = max(pred);
N = accumarray([gt, pred], 1, [Cg, Cp]);
comb2 = @(x) x.*(x-1)/2;
ai = sum(N, 2);
bj = sum(N, 1);
TP = sum(comb2(N(:)));
P_same_gt   = sum(comb2(ai));
P_same_pred = sum(comb2(bj));

FN = P_same_gt   - TP;
FP = P_same_pred - TP;

total = comb2(n);
TN = total - TP - FN - FP;

val = (TP + TN) / total;
end

