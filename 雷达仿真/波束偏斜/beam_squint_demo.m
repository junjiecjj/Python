%% beam_squint_complete.m
% 图1–4：固定相移与理想真时延的阵列方向图和增益。
% 图5–6：用宽带脉冲验证射频真时延与等效基带真时延。
% 式号对应《波束偏斜与理想真时延补偿》。不需要通信工具箱。
clear;
clc;
close all;

%% 1. 参数与参考方向
c = 299792458;
fc = 30e9;
B = 6e9;
N = 64;
d = c / (2 * fc);
theta0Deg = 45;
freqScan = linspace(fc - B / 2, fc + B / 2, 301);
angleScanDeg = 20:0.02:70;
elementPosition = (0:N-1).' * d;
width = 8;
height = 4;
linewidth = 2;
colors = {'#F65314', '#00A1F1', '#8A2BE2'};
set(groot, 'defaultAxesFontName', 'Times New Roman');
set(groot, 'defaultTextFontName', 'Times New Roman');
set(groot, 'defaultLegendFontName', 'Times New Roman');

% a(f,theta) = exp(-j*2*pi*f*r*sin(theta)/c)。
% 使用 a/N 作为接收合并权重，使理想峰值功率统一为 1。
a0 = exp(-1j * 2 * pi * fc * elementPosition * sind(theta0Deg) / c);
wPhase = a0 / N;
gainPhase = zeros(numel(freqScan), numel(angleScanDeg));
gainTTD = zeros(size(gainPhase));

%% 2. 计算两种方案的频率—角度响应
for iFreq = 1:numel(freqScan)
    f = freqScan(iFreq);
    A = exp(-1j * 2 * pi * f * elementPosition * sind(angleScanDeg) / c);

    % 固定相移：所有频率共用中心频率处的同一组权重。
    gainPhase(iFreq, :) = abs(wPhase' * A).^2;

    % 理想真时延：补偿相位随实际射频频率 f 线性变化。
    aTarget = exp(-1j * 2 * pi * f * elementPosition * sind(theta0Deg) / c);
    wTTD = aTarget / N;
    gainTTD(iFreq, :) = abs(wTTD' * A).^2;
end

gainPhaseDB = 10 * log10(max(gainPhase, 1e-6));
gainTTDDB = 10 * log10(max(gainTTD, 1e-6));
thetaTheoryDeg = asind((fc ./ freqScan) * sind(theta0Deg));
[~, peakIndex] = max(gainPhase, [], 2);
thetaNumericalDeg = reshape(angleScanDeg(peakIndex), [], 1);
peakAngleErrorDeg = max(abs(thetaNumericalDeg - thetaTheoryDeg.'));

%% 3. 图1：三个频率处的固定相移波束
figure(1);
hold on;
selectedIndex = [1, (numel(freqScan) + 1) / 2, numel(freqScan)];
legendLabels = cell(1, numel(selectedIndex));
for k = 1:numel(selectedIndex)
    iFreq = selectedIndex(k);
    plot(angleScanDeg, gainPhaseDB(iFreq, :), 'Color', colors{k}, 'LineWidth', linewidth);
    legendLabels{k} = sprintf('$f=%.0f~\\mathrm{GHz}$', freqScan(iFreq) / 1e9);
end
xline(theta0Deg, 'k:', 'LineWidth', 1.5, 'HandleVisibility', 'off');
xlim([20, 70]);
ylim([-40, 1]);
xticks(20:10:70);
yticks(-40:10:0);
xlabel('$\theta~(\mathrm{deg})$', 'Interpreter', 'latex');
ylabel('Normalized power (dB)', 'Interpreter', 'latex');
legend(legendLabels, 'Interpreter', 'latex', 'FontSize', 13, 'Location', 'northwest');
formatFigure(gca, width, height, false);
saveFigure(gcf, 'beam_squint_fig1');

%% 4. 图2：固定相移的频率—角度响应
figure(2);
imagesc(angleScanDeg, freqScan / 1e9, gainPhaseDB);
axis xy;
hold on;
plot(thetaTheoryDeg, freqScan / 1e9, 'w--', 'LineWidth', 1.5);
plot([theta0Deg, theta0Deg], [freqScan(1), freqScan(end)] / 1e9, 'w:', 'LineWidth', 1.5);
caxis([-40, 0]);
colormap(parula);
cb = colorbar;
cb.Label.String = 'Normalized power (dB)';
cb.FontSize = 12;
xlabel('$\theta~(\mathrm{deg})$', 'Interpreter', 'latex');
ylabel('$f~(\mathrm{GHz})$', 'Interpreter', 'latex');
xticks(20:10:70);
yticks(27:1:33);
formatFigure(gca, width, height, true);
saveFigure(gcf, 'beam_squint_fig2');

%% 5. 图3：理想真时延的频率—角度响应
figure(3);
imagesc(angleScanDeg, freqScan / 1e9, gainTTDDB);
axis xy;
hold on;
plot([theta0Deg, theta0Deg], [freqScan(1), freqScan(end)] / 1e9, 'w--', 'LineWidth', 1.5);
caxis([-40, 0]);
colormap(parula);
cb = colorbar;
cb.Label.String = 'Normalized power (dB)';
cb.FontSize = 12;
xlabel('$\theta~(\mathrm{deg})$', 'Interpreter', 'latex');
ylabel('$f~(\mathrm{GHz})$', 'Interpreter', 'latex');
xticks(20:10:70);
yticks(27:1:33);
formatFigure(gca, width, height, true);
saveFigure(gcf, 'beam_squint_fig3');

%% 6. 图4：真实目标方向上的增益损失与阵元数的关系
arraySizes = [16, 64, 128];
targetGain = zeros(numel(arraySizes), numel(freqScan));
for iArray = 1:numel(arraySizes)
    currentN = arraySizes(iArray);
    currentPosition = (0:currentN-1).' * d;
    currentWeight = exp(-1j * 2 * pi * fc * currentPosition * sind(theta0Deg) / c) / currentN;
    for iFreq = 1:numel(freqScan)
        aTarget = exp(-1j * 2 * pi * freqScan(iFreq) * currentPosition * sind(theta0Deg) / c);
        targetGain(iArray, iFreq) = abs(currentWeight' * aTarget)^2;
    end
end

figure(4);
hold on;
legendLabels = cell(1, numel(arraySizes) + 1);
for iArray = 1:numel(arraySizes)
    plot(freqScan / 1e9, 10 * log10(max(targetGain(iArray, :), 1e-6)), 'Color', colors{iArray}, 'LineWidth', linewidth);
    legendLabels{iArray} = sprintf('Fixed phase, $N=%d$', arraySizes(iArray));
end
plot(freqScan / 1e9, zeros(size(freqScan)), 'k--', 'LineWidth', linewidth);
legendLabels{end} = 'Ideal TTD';
xlim([freqScan(1), freqScan(end)] / 1e9);
ylim([-50, 1]);
xticks(27:1:33);
yticks(-50:10:0);
xlabel('$f~(\mathrm{GHz})$', 'Interpreter', 'latex');
ylabel('Power at $\theta_0=45^{\circ}$ (dB)', 'Interpreter', 'latex');
legend(legendLabels, 'Interpreter', 'latex', 'FontSize', 13, 'Location', 'south');
formatFigure(gca, width, height, false);
saveFigure(gcf, 'beam_squint_fig4');

%% 7. 数值核对
fprintf('Theoretical and scanned peak-angle error: %.4f deg\n', peakAngleErrorDeg);
for k = 1:numel(selectedIndex)
    iFreq = selectedIndex(k);
    f = freqScan(iFreq);
    aTarget = exp(-1j * 2 * pi * f * elementPosition * sind(theta0Deg) / c);
    targetPower = abs(wPhase' * aTarget)^2;
    fprintf('f = %.1f GHz, peak angle = %.4f deg, target gain = %.4f dB\n', f / 1e9, thetaTheoryDeg(iFreq), 10 * log10(max(targetPower, eps)));
end

%% 8. 宽带脉冲和时间采样，共用第1节的阵列参数
thetaTestDeg = [theta0Deg, 47];
m = (0:N-1).';
tauRef = 3.137e-9;                   % 参考阵元的物理传播时延
gamma = 0.8 * exp(1j * 0.37);        % 公共复传播系数
sigma = 0.10e-9;                     % 高斯包络的时间尺度
Ts = 5e-12;                          % 200 GHz 采样率，用于观察通带信号
Nt = 4096;
t = (0:Nt-1) * Ts;
sTx = @(tEval) exp(-0.5 * (tEval / sigma).^2);
xRF = @(tEval) sTx(tEval) .* exp(1j * 2 * pi * fc * tEval);    % 式(2)
lo = exp(-1j * 2 * pi * fc * t);

deltaTau0 = m * d / c * sind(theta0Deg);      % 式(10)
Tref = max(deltaTau0);
Tm = Tref - deltaTau0;                       % 式(25)
hPS = exp(1j * 2 * pi * fc * deltaTau0);      % 式(11)
hTTD = exp(-1j * 2 * pi * fc * Tm);          % 式(32)

%% 9. 两条链路：在射频施加时延，或在基带复现同一时延
yRF = complex(zeros(numel(thetaTestDeg), Nt));
yBB = yRF;
yPS = yRF;
yDelayOnly = yRF;
arrayError = zeros(size(thetaTestDeg));
outputError = zeros(size(thetaTestDeg));

for k = 1:numel(thetaTestDeg)
    theta = thetaTestDeg(k);
    tau = tauRef + m * d / c * sind(theta);   % 式(3)、(4)

    % 射频链路：传播 → 各通道射频延迟 → 求平均 → 下变频。
    rRF = @(tEval) gamma * xRF(tEval - tau);  % 式(5)
    rFromRF = rRF(t) .* lo;                  % 式(7)：未做波束形成
    zRF = rRF(t - Tm);                       % 式(26)
    yRF(k, :) = mean(zRF, 1) .* lo;           % 先合并再下变频；设计方向见式(28)

    % 基带链路：直接生成阵元基带信号 → 各通道延迟及相位补偿 → 求平均。
    rBB = @(tEval) gamma * sTx(tEval - tau) .* exp(-1j * 2 * pi * fc * tau); % 式(30)
    r = rBB(t);
    rDelayed = rBB(t - Tm);                  % 直接在偏移时刻求值，实现理想分数时延
    yBB(k, :) = mean(hTTD .* rDelayed, 1);    % 式(32)
    yPS(k, :) = mean(hPS .* r, 1);            % 式(31)
    yDelayOnly(k, :) = mean(rDelayed, 1);     % 对照：故意省略式(32)的相位因子

    arrayError(k) = norm(rFromRF - r, 'fro') / norm(r, 'fro');
    outputError(k) = norm(yRF(k, :) - yBB(k, :)) / norm(yRF(k, :));
end

% 式(34)：用发射包络独立构造设计方向上的理论参考。
alpha = gamma * exp(-1j * 2 * pi * fc * tauRef);
yRef = alpha * sTx(t - tauRef - Tref) * exp(-1j * 2 * pi * fc * Tref);
referenceError = norm(yBB(1, :) - yRef) / norm(yRef);
referencePeak = max(abs(yRef));
delayOnlyPeakDB = 20 * log10(max(abs(yDelayOnly(1, :))) / referencePeak);

%% 10. 对合并后的波形作 FFT，仅用于检验式(37)–(40)
xi = (-Nt/2:Nt/2-1) / (Nt * Ts);
inBand = abs(xi) <= B / 2;
f = fc + xi(inBand);
refSpectrum = fftshift(fft(alpha * sTx(t - tauRef)));         % 式(38)中的 alpha*S
YBB = fftshift(fft(yBB, [], 2), 2);
YPS = fftshift(fft(yPS, [], 2), 2);
HBB = YBB(:, inBand) ./ refSpectrum(inBand);
HPS = YPS(:, inBand) ./ refSpectrum(inBand);
ATTDEst = HBB .* exp(1j * 2 * pi * f * Tref);                 % 式(38)：去共同延时，仅用于提取阵列因子
AttdTheory = complex(zeros(size(ATTDEst)));
ApsTheory = complex(zeros(size(HPS)));

for k = 1:numel(thetaTestDeg)
    theta = thetaTestDeg(k);
    epsilon = (m * d / c) * (sind(theta) - sind(theta0Deg));   % 式(35)
    AttdTheory(k, :) = mean(exp(-1j * 2 * pi * epsilon * f), 1); % 式(39)
    phasePS = (m * d / c) * (f * sind(theta) - fc * sind(theta0Deg));
    ApsTheory(k, :) = mean(exp(-1j * 2 * pi * phasePS), 1);    % 式(18)
end

spectrumErrorTTD = max(max(abs(ATTDEst - AttdTheory)));
spectrumErrorPS = max(max(abs(HPS - ApsTheory)));
unitGainError = max(abs(abs(ATTDEst(1, :)) - 1));             % 式(40)
envelopeError = max(abs(abs(yBB(1, :)) - abs(yRef))) / referencePeak;

fprintf('Angle (deg)   Element RF/BB error   Output RF/BB error\n');
for k = 1:numel(thetaTestDeg)
    fprintf('%10.1f   %19.3e   %18.3e\n', thetaTestDeg(k), arrayError(k), outputError(k));
end
fprintf('On-angle complex waveform error vs. Eq. (34): %.3e\n', referenceError);
fprintf('On-angle envelope error vs. Eq. (34):       %.3e\n', envelopeError);
fprintf('Complex TTD array-factor error vs. Eq. (39): %.3e\n', spectrumErrorTTD);
fprintf('Complex fixed-phase factor error vs. Eq. (18): %.3e\n', spectrumErrorPS);
fprintf('On-angle TTD unit-gain error vs. Eq. (40): %.3e\n', unitGainError);
fprintf('Delay-only envelope peak relative to TTD: %.2f dB\n', delayOnlyPeakDB);
assert(max([arrayError, outputError, referenceError, spectrumErrorTTD, spectrumErrorPS, unitGainError]) < 1e-10, ...
    'RF/baseband or theoretical/numerical mismatch exceeds tolerance.');

%% 11. 图5：设计方向上的包络，共用同一个归一化基准
figure(5);
plot(t * 1e9, abs(yPS(1, :)) / referencePeak, '-', 'Color', colors{1}, 'LineWidth', linewidth);
hold on;
plot(t * 1e9, abs(yBB(1, :)) / referencePeak, '-', 'Color', colors{2}, 'LineWidth', linewidth);
plot(t * 1e9, abs(yDelayOnly(1, :)) / referencePeak, '-.', 'Color', colors{3}, 'LineWidth', linewidth);
plot(t * 1e9, abs(yRef) / referencePeak, 'k--', 'LineWidth', 1.2);
xlim([tauRef - 4*sigma, tauRef + Tref + 4*sigma] * 1e9);
ylim([0, 1.06]);
xlabel('Time (ns)', 'Interpreter', 'latex');
ylabel('Normalized envelope magnitude', 'Interpreter', 'latex');
lgd = legend({'Fixed phase', 'Baseband TTD', 'Delay only', 'Reference, Eq. (34)'}, ...
    'Interpreter', 'latex', 'Location', 'northwest');
formatAndSave(gcf, gca, lgd, width, height, 'beam_squint_fig5');

%% 12. 图6：由时域脉冲输出提取的归一化阵列增益
figure(6);
plot(f / 1e9, 20 * log10(max(abs(HPS(1, :)), 1e-3)), '-', 'Color', colors{1}, 'LineWidth', linewidth);
hold on;
plot(f / 1e9, 20 * log10(max(abs(ATTDEst(1, :)), 1e-3)), '-', 'Color', colors{2}, 'LineWidth', linewidth);
plot(f / 1e9, 20 * log10(max(abs(ATTDEst(2, :)), 1e-3)), '-.', 'Color', colors{3}, 'LineWidth', linewidth);
xlim((fc + [-B/2, B/2]) / 1e9);
ylim([-40, 1]);
xticks((fc + linspace(-B/2, B/2, 7)) / 1e9);
yticks(-40:10:0);
xlabel('RF frequency (GHz)', 'Interpreter', 'latex');
ylabel('Normalized array gain (dB)', 'Interpreter', 'latex');
labels = {sprintf('Fixed phase, $%g^\\circ$', thetaTestDeg(1)), ...
    sprintf('Baseband TTD, $%g^\\circ$', thetaTestDeg(1)), ...
    sprintf('Baseband TTD, $%g^\\circ$', thetaTestDeg(2))};
lgd = legend(labels, 'Interpreter', 'latex', 'Location', 'southwest');
formatAndSave(gcf, gca, lgd, width, height, 'beam_squint_fig6');

%% 绘图辅助函数
function formatFigure(ax, width, height, hasColorbar)
    fig = ancestor(ax, 'figure');
    set(fig, 'Units', 'inches', 'Position', [1, 1, width, height], 'Color', 'white', 'Renderer', 'painters');
    set(fig, 'PaperUnits', 'inches', 'PaperPosition', [0, 0, width, height], 'PaperSize', [width, height]);
    set(ax, 'FontName', 'Times New Roman', 'FontSize', 16, 'LineWidth', 1, 'Layer', 'bottom');
    ax.XLabel.FontSize = 16;
    ax.YLabel.FontSize = 16;
    if hasColorbar
        set(ax, 'Units', 'normalized', 'Position', [0.11, 0.14, 0.71, 0.82]);
    else
        grid(ax, 'on');
        set(ax, 'GridLineStyle', '--', 'GridAlpha', 0.2, 'Units', 'normalized', 'Position', [0.11, 0.14, 0.87, 0.82]);
    end
    drawnow;
end

function saveFigure(fig, filename)
    print(fig, filename, '-dpng', '-r600');
    print(fig, filename, '-dpdf', '-painters');
end

function formatAndSave(fig, ax, lgd, width, height, filename)
    set(fig, 'Units', 'inches', 'Position', [1, 1, width, height], 'Color', 'white', 'Renderer', 'painters');
    set(fig, 'PaperUnits', 'inches', 'PaperPosition', [0, 0, width, height], 'PaperSize', [width, height]);
    set(ax, 'FontName', 'Times New Roman', 'FontSize', 16, 'LineWidth', 1, 'Layer', 'bottom');
    set(ax.XLabel, 'FontSize', 16);
    set(ax.YLabel, 'FontSize', 16);
    set(lgd, 'FontName', 'Times New Roman', 'FontSize', 13, 'FontWeight', 'normal', 'LineWidth', 1);
    grid(ax, 'on');
    set(ax, 'GridLineStyle', '--', 'GridAlpha', 0.2, 'Units', 'normalized', 'Position', [0.11, 0.12, 0.87, 0.86]);
    drawnow;
    saveFigure(fig, filename);
end