module extend8(input wire [7:0] x, output wire [15:0] y);
  assign y = {8'b0, x};
endmodule
