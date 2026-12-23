%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
cmd='wmic diskdrive get SerialNumber';
[~,result]=system(cmd);
fields=textscan(result,'%s','Delimiter','/n');
fields=strtrim(fields{1});
serialNO=fields{2};%%µ√µΩ–Ú¡–∫≈ 
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%