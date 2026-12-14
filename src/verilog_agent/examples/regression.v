module tb;
  reg signed [7:0] x;
  wire [15:0] y;
  reg signed [15:0] expected;
  integer i;
  extend8 dut(.x(x), .y(y));
  initial begin
    for (i = 0; i < 256; i = i + 1) begin
      x = i;
      expected = x;
      #1;
      if (y !== expected)
        $fatal(1, "MISMATCH signal=y cycle=%0d input=%h expected=%h actual=%h", i, x, expected, y);
    end
    $display("256 vectors passed");
    $display("TEST_PASS");
    $finish;
  end
endmodule
