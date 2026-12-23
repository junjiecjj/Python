function sea_sigma_0 = Sigma0_sea(thetag, lambda, clasify)
%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%*******反射系数产生程序                                ****************%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% thetag 入射余角
% lambda 波长
% clasify(4) 海杂波小类划分：1：一级海情；2：二级海情，3：三级海情；4：四级海情，5：五级海情
%%
beta0 = (2.44 * (clasify(4)+ 1) .^ 1.08) / 57.29;   %单位为弧度rad
thetac = asin(lambda/(4*pi*(0.025 + 0.046 * clasify(4)^1.72)));
sigmac = 1;
if thetag < thetac
    K = 1.9;
    sigmac = (thetag / thetac).^K;
end
sea_sigma_0 = 4*(10^-7) * (10.^(0.6 * (clasify(4) + 1 ))) * sigmac * sin(thetag) / lambda + (cot(beta0))^2 * exp(-(tan(pi/2 - thetag) / tan(beta0))^2);