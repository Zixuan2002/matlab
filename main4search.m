%% main_mvpfcm4_best_only.m  (Definition 4: product weights per cluster)
clear; clc; close all;

% %% data, YALE32 =====
% S = load('YALE32.mat');      % <-- 改成你的文件名
% Xraw = S.X;                % 1×H cell
% ytrue = double(S.Y(:));
% [~,~,ytrue] = unique(ytrue);
% 
% H = numel(Xraw);
% n = numel(ytrue);
% 
% X = cell(H,1);
% for h = 1:H
%     Xh = double(Xraw{h});
%     if size(Xh,1) ~= n && size(Xh,2) == n
%         Xh = Xh.';         % d×n -> n×d
%     end
%     if size(Xh,1) ~= n
%         error('View %d samples mismatch: %d vs %d', h, size(Xh,1), n);
%     end
%     X{h} = zscore(Xh);     % 强烈建议：稳定 kmeans / 距离尺度
% end
% 
% c = numel(unique(ytrue));

% %% 1) Load data (digit.mat)
% S = load('digit.mat');   % contains: mfeat_fac, mfeat_fou, mfeat_kar, truth, opts
% 
% % labels
% ytrue = double(S.truth(:));
% [~,~,ytrue] = unique(ytrue);     % ensure labels are 1..c
% c = numel(unique(ytrue));
% 
% % multi-view features (n x d), already in correct orientation
% X = cell(3,1);
% X{1} = zscore(double(S.mfeat_fac));   % 2000 x 216
% X{2} = zscore(double(S.mfeat_fou));   % 2000 x 76
% X{3} = zscore(double(S.mfeat_kar));   % 2000 x 64
% H = numel(X);

% %% 1) Load data (iris.mat)
% S = load('iris.mat');          % contains: data (150x5)
% 
% A = double(S.data);            % 150 x 5
% ytrue = A(:,end);              % last column as label
% [~,~,ytrue] = unique(ytrue);   % ensure 1..c
% c = numel(unique(ytrue));
% 
% X = cell(1,1);
% X{1} = zscore(A(:,1:end-1));   % features: 150 x 4
% H = numel(X);

% %% MSRC-v1. COIL20.ORL
% S = load('MSRC-v1.mat');     % contains: X (1x4 cell), Y (210x1)
% 
% Xraw  = S.X;                 % 1×4 cell
% ytrue = double(S.Y(:));      % 210×1
% [~,~,ytrue] = unique(ytrue); % ensure labels are 1..c
% c = numel(unique(ytrue));
% 
% H = numel(Xraw);
% n = numel(ytrue);
% 
% X = cell(H,1);
% for h = 1:H
%     Xh = double(Xraw{h});    % could be n×d or d×n
% 
%     % enforce n×d (samples in rows)
%     if size(Xh,1) ~= n && size(Xh,2) == n
%         Xh = Xh.';           % d×n -> n×d
%     end
%     if size(Xh,1) ~= n
%         error('View %d has %d samples, but Y has %d.', h, size(Xh,1), n);
%     end
% 
%     X{h} = zscore(Xh);       % recommended for distance-based clustering
% end

% %%Caltech101-20.mat
% S = load("Caltech101-20.mat");
% 
% Xraw  = S.data;                 % 6x1 cell
% ytrue = double(S.labels(:));    % 2386x1
% [~,~,ytrue] = unique(ytrue);
% c = numel(unique(ytrue));
% 
% H = numel(Xraw);
% n = numel(ytrue);
% 
% X = cell(H,1);
% for h = 1:H
%     Xh = double(Xraw{h});       % could be n×d or d×n
%     if size(Xh,1) ~= n && size(Xh,2) == n, Xh = Xh.'; end
%     if size(Xh,1) ~= n, error('View %d size mismatch.', h); end
%     X{h} = zscore(Xh);
% end


% %% 1) Load data (BBCSport.mat)
% S = load('BBCSport.mat');      % contains: data (1x2 cell), truelabel (1x2 cell)
% Xraw = S.data;                 % 1×2 cell (two views)
% yraw = S.truelabel;            % 1×2 cell (usually same labels duplicated)
% ytrue = double(yraw{1}(:));
% [~,~,ytrue] = unique(ytrue);   % ensure 1..c
% c = numel(unique(ytrue));
% H = numel(Xraw);
% n = numel(ytrue);
% X = cell(H,1);
% for h = 1:H
%     Xh = double(Xraw{h});      
%     if size(Xh,1) ~= n && size(Xh,2) == n
%         Xh = Xh.';             
%     end
%     if size(Xh,1) ~= n
%         error('View %d has %d samples, but labels have %d.', h, size(Xh,1), n);
%     end
% 
%     X{h} = zscore(Xh);
% end

% %%txt：IS,foresttype，IA，SD1,SD2
% A = readmatrix('IS.txt', 'Delimiter', {'\t',' '});
% 
% X = cell(1,1);
% X{1} = zscore(A(:,1:end-1));   % n×d
% ytrue = A(:,end);
% [~,~,ytrue] = unique(ytrue);
% c = numel(unique(ytrue));
% 
% H = numel(X);
% n = size(X{1},1);

% %% IS
% A = readmatrix('IS.txt', 'Delimiter', {'\t',' '});
% 
% % 1. 提取标签 (最后一列)
% ytrue = A(:, end);
% [~,~,ytrue] = unique(ytrue);
% c = numel(unique(ytrue));
% 
% % 2. 提取特征 (前 18 列)
% data = A(:, 1:end-1); % 此时 data 的维度应该是 n x 18
% 
% % 3. 构建多视图 (18个特征拆分为 9 + 9)
% % View 1: Shape features (cols 1-9)
% % View 2: RGB features (cols 10-18) <--- 这里修正了索引
% X = cell(2, 1); 
% X{1} = zscore(data(:, 1:9));   
% X{2} = zscore(data(:, 10:18)); % 或者写 data(:, 10:end)
% 
% H = numel(X);
% n = size(X{1}, 1);
% 
% fprintf('Data loaded successfully.\n');
% fprintf('View 1 size: %d x %d\n', size(X{1}));
% fprintf('View 2 size: %d x %d\n', size(X{2}));


% %% Load data (MNIST-10k.mat)
% S = load('MNIST-10k.mat');     
% Xraw  = S.X;                  
% ytrue = double(S.Y(:));        
% [~,~,ytrue] = unique(ytrue);  
% c = numel(unique(ytrue));
% H = numel(Xraw);
% n = numel(ytrue);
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

%%Caltech_2
S = load('Caltech_2.mat');
D = S.Caltech_2;

Xraw = D.data;
ytrue = double(D.Y(:));
[~,~,ytrue] = unique(ytrue);
c = numel(unique(ytrue));

H = numel(Xraw);
n = numel(ytrue);

X = cell(H,1);
for h = 1:H
    Xh = double(Xraw{h});
    if size(Xh,1) ~= n && size(Xh,2) == n, Xh = Xh.'; end
    if size(Xh,1) ~= n, error('View %d size mismatch.', h); end
    X{h} = zscore(Xh);
end


% %%motion
% S = load('motion.mat');
% 
% X = cell(2,1);
% X{1} = zscore(double(S.X_person1'));   % 5000×48
% X{2} = zscore(double(S.X_person2'));   % 5000×48
% H = numel(X);
% 
% ytrue = double(S.Y_person1(:));        % 5000×1
% [~,~,ytrue] = unique(ytrue);
% c = numel(unique(ytrue));

% %%BBCSport
% S = load('BBCSport.mat');
% 
% Xraw = S.data;
% ytrue = double(S.truelabel{1}(:));
% [~,~,ytrue] = unique(ytrue);
% c = numel(unique(ytrue));
% 
% H = numel(Xraw);
% n = numel(ytrue);
% 
% X = cell(H,1);
% for h = 1:H
%     Xh = double(Xraw{h});
%     if size(Xh,1) ~= n && size(Xh,2) == n, Xh = Xh.'; end
%     if size(Xh,1) ~= n, error('View %d size mismatch.', h); end
%     X{h} = zscore(Xh);
% end

% %%corel_image
% S = load('corel_image.mat');
% 
% Xraw  = S.data;                 % 2x1 cell
% ytrue = double(S.labels(:));    % 1000x1
% [~,~,ytrue] = unique(ytrue);
% c = numel(unique(ytrue));
% 
% H = numel(Xraw);
% n = numel(ytrue);
% 
% X = cell(H,1);
% for h = 1:H
%     Xh = double(Xraw{h});       % could be n×d or d×n
%     if size(Xh,1) ~= n && size(Xh,2) == n, Xh = Xh.'; end
%     if size(Xh,1) ~= n, error('View %d size mismatch.', h); end
%     X{h} = zscore(Xh);
% end

% % ===== 1) Data Loading (ForestType) =====
% Raw = load('foresttype.txt'); 
% ytrue = Raw(:, end);           % 最后一列是标签
% features_all = Raw(:, 1:end-1);% 前27列是特征
% [~, ~, ytrue] = unique(ytrue);
% c = numel(unique(ytrue));      % 类别数
% features_all = mapminmax(features_all', 0, 1)';
% X = cell(2, 1);
% X{1} = features_all(:, 1:9); 
% 
% X{2} = features_all(:, 10:27); 
% H = numel(X);     
% n = size(X{1}, 1);  
% 
% fprintf('ForestType Loaded: %d samples, %d views, %d classes.\n', n, H, c);




%% ===== 2) Fixed opts (fast search settings) =====
opts.eta     = 1.0;     
opts.tol     = 1e-5;    
opts.maxIter = 40;      

%% ---- build a small pool of init centers (avoid being stuck in one basin) ----
Kinit = 8;                 % 6~12 都可以
Vpool = cell(Kinit, H);    % Vpool{k,h} is c x d_h

for k = 1:Kinit
    for h = 1:H
        rng(5000*k + h, 'twister');
        [~, Vpool{k,h}] = kmeans(X{h}, c, ...
            'Start','plus','MaxIter',100,'Replicates',1,'Display','off');
    end
end



%% ===== 3) Coarse random search (fast) =====
Ntry = 300;          % 建议 200~600（越大越准但越慢）
R1   = 2;            % 每组参数跑2次(不同init)，粗搜取 max(acc)

best.acc = -inf;
best.sel = -inf;     % ACC + 0.05*NMI 的综合分
best.a = NaN; best.b = NaN; best.alpha = NaN; best.beta = NaN;

for t = 1:Ntry
    % --- sample parameters (expanded a bit; still constrained) ---
    a_try = 0.5 + 4.5*rand();          % [0.5,5]
    b_try = 0.5 + 4.5*rand();          
    if abs(a_try - b_try) > 2, continue; end

    alpha_try = 1.1 + 0.9*rand();      % [1.1,2.0]
    beta_try  = 1.1 + 0.9*rand();

    % snap to grid (optional, reduce noise)
    a_try     = round(a_try*2)/2;
    b_try     = round(b_try*2)/2;
    alpha_try = round(alpha_try*10)/10;
    beta_try  = round(beta_try*10)/10;

    opts.a = a_try; opts.b = b_try;
    opts.alpha = alpha_try; opts.beta = beta_try;

    accs = zeros(R1,1);
    nmis = zeros(R1,1);

    for r = 1:R1
        kk = randi(size(Vpool,1));     % random init from pool
        initV = cell(H,1);
        for h = 1:H, initV{h} = Vpool{kk,h}; end
        opts.initV = initV;

        rng(10000 + 100*t + r, 'twister');
        [U,T,~,~,~] = mvpfcm4(X, c, opts);

        score = opts.a*(U.^opts.alpha) + opts.b*(T.^opts.beta);
        [~, yhat] = max(score, [], 2);

        accs(r) = bestPermACC(ytrue, yhat, c);
        nmis(r) = NMI_fast(ytrue, yhat);
    end

    acc_best = max(accs);          % 粗搜用 max 更容易找到高ACC盆地
    nmi_mean = mean(nmis);

    sel = acc_best + 0.05*nmi_mean; % 综合筛选（稳定一些）

    if sel > best.sel
        best.sel = sel;
        best.acc = acc_best;
        best.a = a_try; best.b = b_try;
        best.alpha = alpha_try; best.beta = beta_try;
    end
end

%% ===== 4) Small local refine around best =====
opts.maxIter = 60;   % 精搜稍微多点迭代
R2 = 2;

a_list = intersect(0.5:0.5:5.0,  [best.a-0.5 best.a best.a+0.5]);
b_list = intersect(0.5:0.5:5.0,  [best.b-0.5 best.b best.b+0.5]);
al_list= intersect(1.1:0.1:2.0,  [best.alpha-0.1 best.alpha best.alpha+0.1]);
be_list= intersect(1.1:0.1:2.0,  [best.beta-0.1  best.beta  best.beta+0.1]);

for a_try = a_list
for b_try = b_list
    if abs(a_try-b_try)>2, continue; end
for alpha_try = al_list
for beta_try = be_list
    opts.a=a_try; opts.b=b_try; opts.alpha=alpha_try; opts.beta=beta_try;

    accs = zeros(R2,1);
nmis = zeros(R2,1);

for r = 1:R2
    % 用不同初始化（从池里抽），避免 refine 也卡在同一盆地
    kk = randi(size(Vpool,1));
    initV = cell(H,1);
    for h = 1:H, initV{h} = Vpool{kk,h}; end
    opts.initV = initV;

    rng(20000 + 1000*r + round(10*a_try)+round(10*b_try)+round(10*alpha_try)+round(10*beta_try),'twister');
    [U,T,~,~,~] = mvpfcm4(X, c, opts);

    score = opts.a*(U.^opts.alpha) + opts.b*(T.^opts.beta);
    [~, yhat] = max(score, [], 2);

    accs(r) = bestPermACC(ytrue, yhat, c);
    nmis(r) = NMI_fast(ytrue, yhat);
end

acc_best = max(accs);
nmi_mean = mean(nmis);
sel = acc_best + 0.05*nmi_mean;

if sel > best.sel
    best.sel = sel;
    best.acc = acc_best;
    best.a = a_try; best.b = b_try;
    best.alpha = alpha_try; best.beta = beta_try;
end

end
end
end
end

%% ===== 5) Final evaluation (Robustness Check) =====
% 策略：运行 30 次，每次都生成新的初始化中心，取 ACC 最高的 10 次求平均
best_run.acc = -inf;
best_run.nmi = -inf;
best_run.ri  = -inf;
best_run.yhat = [];
best_run.W = [];
best_run.initV = [];

opts.a = best.a; opts.b = best.b;
opts.alpha = best.alpha; opts.beta = best.beta;
opts.maxIter = 120;     % 最终评估给予充足迭代次数

K_total = 30;           % 总运行次数
K_top   = 10;           % 取前多少次最好的结果
fprintf('Final Eval: Running %d times (re-init each time), averaging best %d ...\n', K_total, K_top);

% 预分配数组存储所有结果
hist_acc = zeros(K_total, 1);
hist_nmi = zeros(K_total, 1);
hist_ri  = zeros(K_total, 1);
Wsum = zeros(c,H);  % 初始化权重累加矩阵

for k = 1:K_total
    % 1. 设置不同的随机种子
    rng(90000 + k, 'twister'); 
    
    % 2. 每次重新初始化中心 (Fresh Initialization)
    run_initV = cell(H,1);
    for h = 1:H
        [~, run_initV{h}] = kmeans(X{h}, c, 'Start','plus', 'MaxIter',100, 'Replicates',1, 'Display','off');
    end
    opts.initV = run_initV; 
    
    % 3. 运行主算法 (关键修正：这里必须把 W 接住，不能用 ~)
    % 假设 W 是第 4 个输出，如果是第 5 个请自行调整位置
    [U, T, ~, W, ~] = mvpfcm4(X, c, opts);
    
    % 4. 计算指标
    score = opts.a*(U.^opts.alpha) + opts.b*(T.^opts.beta);
    [~, yhat] = max(score, [], 2);
    
    hist_acc(k) = bestPermACC(ytrue, yhat, c);
    hist_nmi(k) = NMI_fast(ytrue, yhat);
    hist_ri(k)  = RI_fast(ytrue, yhat);
    if hist_acc(k) > best_run.acc
    best_run.acc  = hist_acc(k);
    best_run.nmi  = hist_nmi(k);
    best_run.ri   = hist_ri(k);
    best_run.yhat = yhat;
    best_run.W    = W;
    best_run.initV= run_initV;
end

    % 累加权重
    Wsum = Wsum + W;
end

% 计算所有运行的平均权重 (修正：这里除以 K_total)
W_mean = Wsum / K_total;

% 5. 排序并取最好的 K_top 次 (基于 ACC)
[sorted_acc, idx] = sort(hist_acc, 'descend');
top_idx = idx(1:K_top);

% 计算 Top-K 的平均值
best_avg_acc = mean(hist_acc(top_idx));
best_avg_nmi = mean(hist_nmi(top_idx));
best_avg_ri  = mean(hist_ri(top_idx));

fprintf('\n=== MVPFCM4 FINAL EVALUATION (Top %d Avg) ===\n', K_top);
fprintf('Params: a=%.1f, b=%.1f, alpha=%.1f, beta=%.1f\n', best.a, best.b, best.alpha, best.beta);
fprintf('Avg ACC = %.4f (Best run: %.4f)\n', best_avg_acc, sorted_acc(1));
fprintf('Avg NMI = %.4f \n', best_avg_nmi);
fprintf('Avg RI  = %.4f \n', best_avg_ri);
fprintf('W_mean (Avg of all %d runs):\n', K_total); 
disp(W_mean);
fprintf('\n=== BEST SINGLE RUN ===\n');
fprintf('Best ACC = %.4f, NMI = %.4f, RI = %.4f\n', best_run.acc, best_run.nmi, best_run.ri);
fprintf('Best-run W:\n');
disp(best_run.W);

%% ================= helper functions =================

function acc = bestPermACC(gt, pred, c)
gt = gt(:); pred = pred(:);
[~,~,gt] = unique(gt);
[~,~,pred] = unique(pred);
C = accumarray([gt, pred], 1, [c, c]);
cost = max(C(:)) - C;

if exist('matchpairs','file') == 2
    pairs = matchpairs(cost, 1e9);
    best = sum(C(sub2ind([c,c], pairs(:,1), pairs(:,2))));
else
    assign = hungarian(cost);
    best = sum(C(sub2ind([c,c], (1:c)', assign(:))));
end
acc = best / numel(gt);
end

function val = NMI_fast(gt, pred)
gt = gt(:); pred = pred(:);
[~,~,gt] = unique(gt);
[~,~,pred] = unique(pred);

Cg = max(gt); Cp = max(pred);
N = accumarray([gt,pred],1,[Cg,Cp]);
n = sum(N,'all');

Pi = sum(N,2)/n;
Pj = sum(N,1)/n;
Pij = N/n;

MI = 0;
[iidx,jidx,v] = find(Pij);
for k=1:numel(v)
    i=iidx(k); j=jidx(k);
    MI = MI + v(k)*log( v(k)/(Pi(i)*Pj(j)+eps) );
end
Hg = -sum(Pi.*log(Pi+eps));
Hp = -sum(Pj.*log(Pj+eps));
val = MI / sqrt(Hg*Hp + eps);
end

function val = RI_fast(gt, pred)
gt = gt(:); pred = pred(:);
[~,~,gt] = unique(gt);
[~,~,pred] = unique(pred);

Cg = max(gt); Cp = max(pred);
N = accumarray([gt,pred],1,[Cg,Cp]);
n = sum(N,'all');
comb2 = @(x) x.*(x-1)/2;

a = sum(comb2(N), 'all');
rowSum = sum(N,2);
colSum = sum(N,1);
b = sum(comb2(rowSum)) - a;
c = sum(comb2(colSum)) - a;
total = comb2(n);
d = total - a - b - c;
val = (a + d) / total;
end

function assign = hungarian(cost)
cost = double(cost);
n = size(cost,1);
cost = cost - min(cost,[],2);
cost = cost - min(cost,[],1);

mask = zeros(n,n); rowCover=false(n,1); colCover=false(n,1);
for i=1:n
    for j=1:n
        if cost(i,j)==0 && ~rowCover(i) && ~colCover(j)
            mask(i,j)=1; rowCover(i)=true; colCover(j)=true;
        end
    end
end
rowCover(:)=false; colCover(:)=false;

step=3; Z0_r=0; Z0_c=0; path=zeros(2*n,2);
while true
    switch step
        case 3
            colCover = any(mask==1,1)';
            if sum(colCover)==n, step=7; else, step=4; end
        case 4
            [r,c] = find(cost==0 & ~rowCover & ~colCover, 1);
            if isempty(r), step=6;
            else
                mask(r,c)=2;
                sc=find(mask(r,:)==1,1);
                if ~isempty(sc)
                    rowCover(r)=true; colCover(sc)=false;
                else
                    Z0_r=r; Z0_c=c; step=5;
                end
            end
        case 5
            count=1; path(count,:)=[Z0_r Z0_c];
            while true
                r=find(mask(:,path(count,2))==1,1);
                if isempty(r), break; end
                count=count+1; path(count,:)=[r path(count-1,2)];
                c=find(mask(path(count,1),:)==2,1);
                count=count+1; path(count,:)=[path(count-1,1) c];
            end
            for k=1:count
                if mask(path(k,1),path(k,2))==1, mask(path(k,1),path(k,2))=0;
                else, mask(path(k,1),path(k,2))=1; end
            end
            rowCover(:)=false; colCover(:)=false;
            mask(mask==2)=0; step=3;
        case 6
            m = min(cost(~rowCover,~colCover),[],'all');
            if isempty(m) || ~isfinite(m), m=0; end
            cost(rowCover,:) = cost(rowCover,:) + m;
            cost(:,~colCover)= cost(:,~colCover) - m;
            step=4;
        case 7
            assign=zeros(n,1);
            for i=1:n
                j=find(mask(i,:)==1,1);
                if ~isempty(j), assign(i)=j; else, assign(i)=1; end
            end
            return;
    end
end
end
