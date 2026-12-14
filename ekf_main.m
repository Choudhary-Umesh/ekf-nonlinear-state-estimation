%% Extended Kalman Filter for a nonlinear system
% AE641 Navigation and Guidance - Course Project
%
% x1(k+1) = -2*x1(k) + 0.1*x1(k)*x2(k) + w(k)
% x2(k+1) = -x1(k) - 2*x2(k)*x1(k) + w(k)
% y(k)    = x1(k) + x2(k) + v(k)
% w ~ N(0,2), v ~ N(0,1), xhat(0|0) = [1;1], P(0|0) = I, y(1) = 2
%
% Compares the standard EKF with a filter that keeps the Jacobian fixed
% at the first estimate xhat(0|0) (called FEJ in our report).
% All figures and text output are saved in the results folder.

clc; clear; close all;

%% Parameters
Q = 2;              % process noise variance
R = 1;              % measurement noise variance
G = [1; 1];         % same w(k) enters both states
H = [1 1];          % measurement Jacobian (constant)
x0_hat = [1; 1];
P0 = eye(2);

N = 50;             % number of steps
limit = 1e8;        % stop the run when |x| crosses this (system blows up)
Nmc = 1000;         % Monte Carlo runs

seed_typical = 122;  % a normal run
seed_hard = 139;    % a run where EKF loses track for some steps

if ~exist('results', 'dir')
    mkdir('results');
end
if exist('results/output.txt', 'file')
    delete('results/output.txt');
end
diary('results/output.txt');

%% Part 1 - first EKF step with the given measurement y(1) = 2
F0 = stateJacobian(x0_hat);
[x1_hat, P1, s] = ekfStep(x0_hat, P0, 2, F0, Q, R, G, H);

fprintf('---- First EKF step (y(1) = 2) ----\n');
fprintf('F at xhat(0|0)   = [%g %g; %g %g]\n', F0(1,1), F0(1,2), F0(2,1), F0(2,2));
fprintf('xhat(1|0)        = [%.4f; %.4f]\n', s.x_pred);
fprintf('P(1|0)           = [%.4f %.4f; %.4f %.4f]\n', s.P_pred(1,1), s.P_pred(1,2), s.P_pred(2,1), s.P_pred(2,2));
fprintf('innovation       = %.4f\n', s.nu);
fprintf('S                = %.4f\n', s.S);
fprintf('K                = [%.4f; %.4f]\n', s.K);
fprintf('xhat(1|1)        = [%.4f; %.4f]\n', x1_hat);
fprintf('P(1|1)           = [%.4f %.4f; %.4f %.4f]\n\n', P1(1,1), P1(1,2), P1(2,1), P1(2,2));

%% Stability of the true system and observability
% fixed points of x = f(x): (0,0) and (-30/61, 30)
fp = [0, -30/61; 0, 30];
fprintf('---- Fixed points ----\n');
for i = 1:2
    lam = eig(stateJacobian(fp(:,i)));
    fprintf('x* = [%.4f; %.4f]   eig(F) = %.4f, %.4f\n', fp(1,i), fp(2,i), lam(1), lam(2));
end
O = [H; H*F0];
fprintf('Observability matrix at xhat(0|0): [%g %g; %g %g], rank = %d\n\n', ...
    O(1,1), O(1,2), O(2,1), O(2,2), rank(O));

%% Part 2 - single runs
[xt, xe, Pe, xf] = runOnce(seed_typical, N, limit, x0_hat, P0, Q, R, G, H);
plotRun(xt, xe, Pe, xf, seed_typical, 'typical');
printRun(xt, xe, Pe, xf, seed_typical);

[xt, xe, Pe, xf] = runOnce(seed_hard, N, limit, x0_hat, P0, Q, R, G, H);
plotRun(xt, xe, Pe, xf, seed_hard, 'hard_case');
printRun(xt, xe, Pe, xf, seed_hard);

%% Part 3 - Monte Carlo
kmax = 20;
lastStep = zeros(Nmc, 1);
relE = nan(Nmc, kmax);  relF = nan(Nmc, kmax);
neesE = nan(Nmc, kmax); neesF = nan(Nmc, kmax);

for r = 1:Nmc
    [xt, xe, Pe, xf, Pf] = runOnce(1000 + r, N, limit, x0_hat, P0, Q, R, G, H);
    K = size(xt, 2) - 1;            % number of measurement steps
    lastStep(r) = K;
    for k = 1:K
        eE = xt(:,k+1) - xe(:,k+1);
        eF = xt(:,k+1) - xf(:,k+1);
        relE(r,k) = norm(eE) / norm(xt(:,k+1));
        relF(r,k) = norm(eF) / norm(xt(:,k+1));
        neesE(r,k) = eE' / Pe(:,:,k+1) * eE;
        neesF(r,k) = eF' / Pf(:,:,k+1) * eF;
    end
end

nAlive = sum(~isnan(relE), 1);
kk = find(nAlive >= 20);            % only steps with enough runs left

medRelE = zeros(size(kk)); medRelF = medRelE; medNE = medRelE; medNF = medRelE;
for j = 1:length(kk)
    k = kk(j);
    a = ~isnan(relE(:,k));
    medRelE(j) = median(relE(a,k));  medRelF(j) = median(relF(a,k));
    medNE(j) = median(neesE(a,k));   medNF(j) = median(neesF(a,k));
end

allN = neesE(~isnan(neesE));
fracOut = mean(allN > 5.99);
fracLost = mean(any(neesE > 13.8, 2));

fprintf('---- Monte Carlo (%d runs) ----\n', Nmc);
fprintf('last step before |x| > 1e8: median = %d, min = %d, max = %d\n', ...
    median(lastStep), min(lastStep), max(lastStep));
fprintf('runs that reached %d steps: %d\n', N, sum(lastStep >= N));
fprintf('EKF NEES above 5.99 (95%% bound): %.1f %% of all steps\n', 100*fracOut);
fprintf('runs where EKF NEES went above 13.8 at least once: %.1f %%\n\n', 100*fracLost);
fprintf(' k   runs   relErr EKF   relErr FEJ    NEES EKF    NEES FEJ\n');
for j = 1:length(kk)
    fprintf('%2d  %5d   %10.3g   %10.3g   %9.3g   %9.3g\n', kk(j), nAlive(kk(j)), ...
        medRelE(j), medRelF(j), medNE(j), medNF(j));
end

figure('Position', [100 100 1100 380]);
subplot(1,3,1)
histogram(lastStep, 'BinMethod', 'integers');
xlabel('Last step before |x| > 10^8'); ylabel('Number of runs');
title('True system blow-up step'); grid on;

subplot(1,3,2)
semilogy(kk, medRelE, 'b-s', kk, medRelF, 'r-^', 'LineWidth', 1.2);
xlabel('Time Step'); ylabel('median ||x - x_{hat}|| / ||x||');
legend('EKF (Std)', 'EKF (FEJ)', 'Location', 'northwest');
title('Relative error'); grid on;

subplot(1,3,3)
semilogy(kk, medNE, 'b-s', kk, medNF, 'r-^', 'LineWidth', 1.2); hold on;
plot(kk, 2*ones(size(kk)), 'k--');
xlabel('Time Step'); ylabel('median NEES');
legend('EKF (Std)', 'EKF (FEJ)', 'Expected = 2', 'Location', 'northwest');
title('NEES'); grid on;
exportgraphics(gcf, 'results/monte_carlo.png', 'Resolution', 150);

diary off;


%% ---------------- Functions ----------------

function x_next = stateTransition(x, w)
% Nonlinear state transition f(x) + G*w
x_next = [ -2*x(1) + 0.1*x(1)*x(2);
           -x(1) - 2*x(2)*x(1) ] + [1; 1]*w;
end

function F = stateJacobian(x)
% Jacobian df/dx evaluated at x
F = [ -2 + 0.1*x(2),  0.1*x(1);
      -1 - 2*x(2),   -2*x(1) ];
end

function [x_upd, P_upd, s] = ekfStep(x, P, y, F, Q, R, G, H)
% One predict + update step. F is the Jacobian used for the covariance.
s.x_pred = stateTransition(x, 0);
s.P_pred = F*P*F' + G*Q*G';
s.nu = y - H*s.x_pred;
s.S = H*s.P_pred*H' + R;
s.K = s.P_pred*H'/s.S;
x_upd = s.x_pred + s.K*s.nu;
IKH = eye(2) - s.K*H;
P_upd = IKH*s.P_pred*IKH' + s.K*R*s.K';     % Joseph form
end

function [xt, xe, Pe, xf, Pf] = runOnce(seed, N, limit, x0_hat, P0, Q, R, G, H)
% Simulate the true system and run both filters on the same measurements.
rng(seed);
x = x0_hat + chol(P0)'*randn(2,1);           % x(0) ~ N(xhat(0|0), P(0|0))
xt = x;  y = [];
for k = 1:N
    x = stateTransition(x, sqrt(Q)*randn);
    vk = sqrt(R)*randn;
    if any(~isfinite(x)) || max(abs(x)) > limit
        break;
    end
    xt(:,end+1) = x; %#ok<AGROW>
    y(end+1) = H*x + vk; %#ok<AGROW>
end

K = length(y);
xe = zeros(2, K+1); Pe = zeros(2, 2, K+1);
xf = zeros(2, K+1); Pf = zeros(2, 2, K+1);
xe(:,1) = x0_hat; Pe(:,:,1) = P0;
xf(:,1) = x0_hat; Pf(:,:,1) = P0;
F_fej = stateJacobian(x0_hat);              % fixed Jacobian for FEJ
for k = 1:K
    F_std = stateJacobian(xe(:,k));
    [xe(:,k+1), Pe(:,:,k+1)] = ekfStep(xe(:,k), Pe(:,:,k), y(k), F_std, Q, R, G, H);
    [xf(:,k+1), Pf(:,:,k+1)] = ekfStep(xf(:,k), Pf(:,:,k), y(k), F_fej, Q, R, G, H);
end
end

function z = slog(x)
% signed log scale so that sign changes and large values both show
z = sign(x).*log10(1 + abs(x));
end

function plotRun(xt, xe, Pe, xf, seed, name)
k = 0:size(xt,2)-1;
sig = [2*sqrt(squeeze(Pe(1,1,:)))'; 2*sqrt(squeeze(Pe(2,2,:)))'];

% True states and EKF estimates
figure;
for i = 1:2
    subplot(2,1,i)
    plot(k, slog(xt(i,:)), 'k-o', k, slog(xe(i,:)), 'b--s', 'LineWidth', 1.2);
    ylabel(sprintf('sign(x_%d) log_{10}(1+|x_%d|)', i, i));
    legend(sprintf('True x_%d', i), sprintf('EKF x_%d (Std)', i), 'Location', 'best');
    title(sprintf('State x_%d  (seed %d)', i, seed));
    grid on;
end
xlabel('Time Step');
exportgraphics(gcf, ['results/states_' name '.png'], 'Resolution', 150);

% Estimation error with +-2 sigma bounds
figure;
for i = 1:2
    subplot(2,1,i)
    e = xt(i,:) - xe(i,:);
    plot(k, e, 'b-s', k, sig(i,:), 'r--', k, -sig(i,:), 'r--', 'LineWidth', 1.2);
    ylabel(sprintf('x_%d - x_{%d,hat}', i, i));
    legend('EKF error', '\pm2\sigma', 'Location', 'best');
    title(sprintf('Estimation error x_%d  (seed %d)', i, seed));
    grid on;
end
xlabel('Time Step');
exportgraphics(gcf, ['results/error_' name '.png'], 'Resolution', 150);

% EKF vs FEJ error
figure;
for i = 1:2
    subplot(2,1,i)
    semilogy(k, abs(xt(i,:) - xe(i,:)), 'b--s', k, abs(xt(i,:) - xf(i,:)), 'r:^', ...
        k, abs(xt(i,:)), 'k-', 'LineWidth', 1.2);
    ylabel(sprintf('|error in x_%d|', i));
    legend('EKF (Std)', 'EKF (FEJ)', sprintf('|true x_%d|', i), 'Location', 'northwest');
    title(sprintf('Std EKF vs FEJ, x_%d  (seed %d)', i, seed));
    grid on;
end
xlabel('Time Step');
exportgraphics(gcf, ['results/std_vs_fej_' name '.png'], 'Resolution', 150);
end

function printRun(xt, xe, Pe, xf, seed)
fprintf('---- Run with seed %d (%d steps before blow-up) ----\n', seed, size(xt,2)-1);
fprintf(' k      x1 true      x1 EKF      x1 FEJ  |     x2 true      x2 EKF      x2 FEJ   NEES EKF\n');
for k = 1:size(xt,2)
    e = xt(:,k) - xe(:,k);
    fprintf('%2d  %11.4g %11.4g %11.4g  | %11.4g %11.4g %11.4g  %8.2f\n', k-1, ...
        xt(1,k), xe(1,k), xf(1,k), xt(2,k), xe(2,k), xf(2,k), e'/Pe(:,:,k)*e);
end
fprintf('\n');
end
