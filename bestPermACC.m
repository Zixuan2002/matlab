%% ===== helper: best permutation ACC (Hungarian Method) =====
function acc = bestPermACC(gt, pred, c)
    % 1. 确保输入是列向量
    gt = gt(:); pred = pred(:);
    
    % 2. 构建混淆矩阵 (Confusion Matrix)
    % C(i,j) 表示真实类 i 被预测为类 j 的样本数量
    % 我们手动构建以确保尺寸为 c x c
    C = zeros(c, c);
    for i = 1:numel(gt)
        if pred(i) >= 1 && pred(i) <= c
            C(gt(i), pred(i)) = C(gt(i), pred(i)) + 1;
        end
    end
    
    % 3. 转化为线性分配问题 (Linear Assignment Problem)
    % 我们想要【最大化】对角线元素之和（匹配正确的数量）
    % MATLAB 的 matchpairs 函数是求解【最小】代价的
    % 所以我们构建代价矩阵 Cost = max_value - C
    costMat = max(C(:)) - C;
    
    % 4. 使用 matchpairs 求解 (MATLAB R2015a+ 内置函数)
    % 如果你的 MATLAB 版本太老没有 matchpairs，需要去下载 munkres.m
    assignment = matchpairs(costMat, 1e9); 
    
    % 5. 计算匹配后的准确率
    correct = 0;
    for i = 1:size(assignment, 1)
        % assignment(i, 1) 是真实标签行
        % assignment(i, 2) 是最佳匹配的预测标签列
        correct = correct + C(assignment(i,1), assignment(i,2));
    end
    
    acc = correct / numel(gt);
end