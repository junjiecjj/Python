function antena_gain = Antena_gain(theta0,phi0,theta_0,phi_0,theta_phi)
%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%*******天线方向图程序                                         ****************%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% prf = 1000;                            % 脉冲重复频率
% lambda = 0.05;                       % 波长
% theta0 = 10*pi/180;                                %天线指向的方位
% phi0 = 0*pi/180;                                   %天线指向的俯仰
% theta_0 = 2;                                %方向图方位上第一个零点宽度
% phi_0 = 2;                                    %方向图俯仰上第一个零点宽度
% theta_phi0                                    %方向图的天线指向的方位和俯仰
% theta_phi_0                                   %方向图方位和俯仰上第一个零点宽度 单位都是度数
%  theta_phi                                     %  %目标或杂波偏离天线指向的方位和俯仰的角度，单位都是弧度
%%
% close all; clear all; clc; 
b_theta = 2*pi / theta_0;
b_phi = 2* pi/ phi_0;
antena_gain =( abs((sin(b_theta* (theta_phi(1)-theta0+eps))./(b_theta*( theta_phi(1)-theta0+eps)))*(sin(b_phi*(theta_phi(2)-phi0+eps))./(b_phi*(theta_phi(2)-phi0+eps)))));