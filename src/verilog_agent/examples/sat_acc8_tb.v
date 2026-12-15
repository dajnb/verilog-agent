module tb;
reg clk=0,rst_n=1,en=0;
reg [7:0] din=0;
wire [7:0] sum;
sat_acc8 dut(.clk(clk),.rst_n(rst_n),.din(din),.en(en),.sum(sum));
always #5 clk=~clk;
task tick(input reg enable,input reg [7:0] data,input reg [7:0] expected);
begin
en=enable;din=data;@(posedge clk);#1;
if(sum!==expected) $fatal(1,"expected=%h actual=%h",expected,sum);
end
endtask
initial begin
#1;rst_n=0;#1;if(sum!==0)$fatal;rst_n=1;
tick(1,100,100);tick(0,100,100);tick(1,155,255);tick(1,1,255);
rst_n=0;#1;if(sum!==0)$fatal;rst_n=1;
tick(1,200,200);tick(1,100,255);
$display("TEST_PASS");$finish;
end
endmodule