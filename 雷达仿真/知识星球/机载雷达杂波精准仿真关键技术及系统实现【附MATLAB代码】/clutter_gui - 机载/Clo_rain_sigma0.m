function clo_rain_sigma_0 = Clo_rain_sigma0(rain_ratio, lambda, clasify)

%%
% temp = pi .^ 5 / lambda .^ 4;
switch clasify(5)
    case 1
%         m = 100;
%         K = abs((m^2 - 1) / (m^2 + 1));
%         a = 200;
        b = 1.6;
%         D6 = a * ((rain_ratio / 10^3) .^ b);
%         clo_rain_sigma_0 = temp * D6 * (K .^ 2);
        clo_rain_sigma_0 = 6*10^-14 * (rain_ratio .^ b) / lambda .^ 4;
         clo_rain_sigma_0 = clo_rain_sigma_0 *10^-6;
    case 2
%         m = 100;
%         K = abs((m^2 - 1) / (m^2 + 1));
%         K = 0.9;
%         D = 100;                        %单位为微米；需要归一标准化
%         D6 = (D / 10^6) .^ 6;
%         clo_rain_sigma_0 = temp * D6 * (K .^ 2);
%         rain_ratio = 4; %以雨杂波作为参考，单位体积的云雨杂波的雷达截面积约为雨杂波的百万分之一；并以中雨作为参考；
%以雨杂波作为参考，单位体积的云雨杂波的雷达截面积约为雨杂波的百万分之一；并以中雨作为参考；
        b = 1.6;
        clo_rain_sigma_0 = 6*10^-14 * (rain_ratio .^ b) / lambda .^ 4;
       
end