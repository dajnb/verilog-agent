module tb;
  reg [7:0] x;
  wire [15:0] y;
  extend8 dut(.x(x), .y(y));
  initial begin
    x = 8'hff;
    #1;
    if (y !== 16'hffff)
      $fatal(1, "MISMATCH signal=y cycle=1 input=%h expected=ffff actual=%h", x, y);
    $display("CHECK_PASS x=ff -> y=ffff (negative input sign extension)");
    $display("TEST_PASS");
    $finish;
  end
endmodule
